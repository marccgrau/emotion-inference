"""FastAPI service for streaming anger inference from microphone audio."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.audio_stream import EmotionStreamProcessor, MicrophoneStreamer
from src.eaa import (
    TARGET_SR,
    ModelBundle,
    StreamingEAA,
    load_audio_bytes,
    load_eaa_from_hub,
    predict_waveform,
)

logger = logging.getLogger("emotion_stream.service")
logging.basicConfig(level=os.getenv("EAA_LOG_LEVEL", "INFO"))


@dataclass
class Settings:
    hf_user: str = "marccgrau"
    repo_sem_adapter: Optional[str] = None
    repo_ac_adapter: Optional[str] = None
    repo_llm_adapter: Optional[str] = None
    repo_fusion_head: Optional[str] = None
    window_sec: float = 2.0
    hop_sec: float = 0.25
    ema_alpha: float = 0.2
    block_seconds: float = 0.25
    history_size: int = 480
    mic_device: Optional[int] = None
    input_samplerate: Optional[int] = None
    lazy_load: bool = False


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning(
            "Invalid float for %s=%s, using default %s", name, value, default
        )
        return default


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning("Invalid int for %s=%s, using default %s", name, value, default)
        return default


def load_settings() -> Settings:
    return Settings(
        hf_user=os.getenv("EAA_HF_USER", Settings.hf_user),
        repo_sem_adapter=os.getenv("EAA_REPO_SEM"),
        repo_ac_adapter=os.getenv("EAA_REPO_AC"),
        repo_llm_adapter=os.getenv("EAA_REPO_LLM"),
        repo_fusion_head=os.getenv("EAA_REPO_FUSION"),
        window_sec=_env_float("EAA_WINDOW_SEC", Settings.window_sec),
        hop_sec=_env_float("EAA_HOP_SEC", Settings.hop_sec),
        ema_alpha=_env_float("EAA_EMA_ALPHA", Settings.ema_alpha),
        block_seconds=_env_float("EAA_BLOCK_SECONDS", Settings.block_seconds),
        history_size=_env_int("EAA_HISTORY", Settings.history_size)
        or Settings.history_size,
        mic_device=_env_int("EAA_MIC_DEVICE", Settings.mic_device),
        input_samplerate=_env_int("EAA_INPUT_SR", Settings.input_samplerate),
        lazy_load=_env_bool("EAA_LAZY_LOAD", Settings.lazy_load),
    )


class EmotionService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._bundle: Optional[ModelBundle] = None
        self._processor: Optional[EmotionStreamProcessor] = None
        self._lock = asyncio.Lock()

    async def ensure_loaded(self) -> None:
        if self._bundle is not None:
            return
        async with self._lock:
            if self._bundle is not None:
                return
            logger.info("Loading EAA model (user=%s)...", self.settings.hf_user)
            loop = asyncio.get_running_loop()
            bundle = await loop.run_in_executor(
                None,
                lambda: load_eaa_from_hub(
                    hf_user=self.settings.hf_user,
                    repo_sem_adapter=self.settings.repo_sem_adapter,
                    repo_ac_adapter=self.settings.repo_ac_adapter,
                    repo_llm_adapter=self.settings.repo_llm_adapter,
                    repo_fusion_head=self.settings.repo_fusion_head,
                ),
            )
            self._bundle = bundle
            logger.info("Model stack ready. Target SR=%s", TARGET_SR)

    async def infer_audio_bytes(self, payload: bytes) -> Dict[str, float]:
        if not payload:
            raise ValueError("empty audio payload")
        await self.ensure_loaded()
        bundle = self._bundle
        if bundle is None:
            raise RuntimeError("Model bundle not available")

        def _run() -> Dict[str, float]:
            wav, duration = load_audio_bytes(payload)
            if duration <= 0.0:
                raise ValueError("invalid or zero-length audio")
            if duration > 20.0:
                raise ValueError("audio longer than maximum 20 seconds")
            score = predict_waveform(wav, bundle)
            return {"score": float(score), "duration": float(duration)}

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _run)

    async def start_stream(self) -> bool:
        await self.ensure_loaded()
        async with self._lock:
            if self._processor and self._processor.is_running():
                return False
            bundle = self._bundle
            if bundle is None:
                raise RuntimeError("Model bundle not available")
            streaming_model = StreamingEAA(
                bundle=bundle,
                window_sec=self.settings.window_sec,
                hop_sec=self.settings.hop_sec,
                ema_alpha=self.settings.ema_alpha,
            )
            streamer = MicrophoneStreamer(
                block_seconds=self.settings.block_seconds,
                input_samplerate=self.settings.input_samplerate,
                device=self.settings.mic_device,
            )
            processor = EmotionStreamProcessor(
                streamer=streamer,
                model=streaming_model,
                max_history=self.settings.history_size,
            )
            self._processor = processor
        processor.start()
        return True

    async def stop_stream(self) -> bool:
        async with self._lock:
            processor = self._processor
            self._processor = None
        if processor:
            processor.stop()
            return True
        return False

    def is_running(self) -> bool:
        processor = self._processor
        return bool(processor and processor.is_running())

    def status(self) -> Dict[str, Optional[float]]:
        processor = self._processor
        running = processor.is_running() if processor else False
        if processor:
            mic_status = processor.streamer.status
            samplerate = processor.streamer.input_samplerate
        else:
            mic_status = "idle"
            samplerate = None
        return {
            "running": running,
            "microphone_status": mic_status,
            "input_samplerate": samplerate,
            "target_samplerate": TARGET_SR,
            "has_model": self._bundle is not None,
        }

    def latest(self) -> Optional[Dict[str, float]]:
        processor = self._processor
        if processor:
            return processor.latest()
        return None

    def history(self) -> List[Dict[str, float]]:
        processor = self._processor
        if processor:
            return list(processor.history())
        return []

    async def shutdown(self) -> None:
        await self.stop_stream()


class StatusResponse(BaseModel):
    running: bool
    microphone_status: str
    input_samplerate: Optional[int]
    target_samplerate: int = Field(default=TARGET_SR)
    has_model: bool


class StreamStateResponse(BaseModel):
    running: bool
    message: str


class AngerScore(BaseModel):
    time_s: float
    raw: float
    smoothed: float
    timestamp: float


class FileInferenceResponse(BaseModel):
    score: float
    duration: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    service = EmotionService(settings)
    app.state.settings = settings
    app.state.service = service
    if not settings.lazy_load:
        try:
            await service.ensure_loaded()
        except Exception as exc:  # pragma: no cover - startup failure
            logger.exception("Failed to load model stack: %s", exc)
            raise
    yield
    await service.shutdown()


app = FastAPI(title="Emotion Stream Service", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service(request: Request) -> EmotionService:
    return request.app.state.service


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/status", response_model=StatusResponse)
async def status(service: EmotionService = Depends(get_service)) -> StatusResponse:
    return StatusResponse(**service.status())


@app.post("/stream/start", response_model=StreamStateResponse)
async def start_stream(
    service: EmotionService = Depends(get_service),
) -> StreamStateResponse:
    started = await service.start_stream()
    message = "stream already running" if not started else "stream started"
    return StreamStateResponse(running=service.is_running(), message=message)


@app.post("/stream/stop", response_model=StreamStateResponse)
async def stop_stream(
    service: EmotionService = Depends(get_service),
) -> StreamStateResponse:
    stopped = await service.stop_stream()
    message = "stream stopped" if stopped else "stream was not running"
    return StreamStateResponse(running=service.is_running(), message=message)


@app.post("/infer/file", response_model=FileInferenceResponse)
async def infer_file(
    file: UploadFile = File(...),
    service: EmotionService = Depends(get_service),
) -> FileInferenceResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="audio file is empty")
    try:
        result = await service.infer_audio_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return FileInferenceResponse(**result)


@app.get("/anger/latest", response_model=AngerScore)
async def anger_latest(service: EmotionService = Depends(get_service)) -> AngerScore:
    latest = service.latest()
    if not latest:
        raise HTTPException(status_code=404, detail="no predictions yet")
    return AngerScore(**latest)


@app.get("/anger/history", response_model=List[AngerScore])
async def anger_history(
    service: EmotionService = Depends(get_service),
) -> List[AngerScore]:
    return [AngerScore(**item) for item in service.history()]


@app.websocket("/ws/anger")
async def anger_ws(websocket: WebSocket, request: Request) -> None:
    await websocket.accept()
    service: EmotionService = request.app.state.service
    last_ts: Optional[float] = None
    try:
        while True:
            if not service.is_running():
                await asyncio.sleep(0.5)
                continue
            latest = service.latest()
            if latest and latest["timestamp"] != last_ts:
                await websocket.send_json(latest)
                last_ts = latest["timestamp"]
            await asyncio.sleep(0.2)
    except WebSocketDisconnect:
        return


if __name__ == "__main__":  # pragma: no cover - manual launch helper
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
