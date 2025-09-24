"""Microphone streaming utilities for the anger inference service."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np
from scipy.signal import resample_poly

from src.eaa import TARGET_SR, StreamingEAA

try:
    import sounddevice as sd
except Exception as exc:  # pragma: no cover - environment specific
    raise RuntimeError(
        "sounddevice is required for microphone streaming. Install it and ensure "
        "your system audio permissions are configured."
    ) from exc


class MicrophoneStreamer:
    """Capture audio chunks from the system microphone in a background callback."""

    def __init__(
        self,
        block_seconds: float = 0.25,
        input_samplerate: Optional[int] = None,
        device: Optional[int] = None,
        channels: int = 1,
        queue_size: int = 32,
    ):
        self.block_seconds = float(block_seconds)
        self.device = device
        self.channels = channels
        self.queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=queue_size)
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()
        self._status = "idle"

        if input_samplerate is None:
            query = sd.query_devices(device=device, kind="input")
            input_samplerate = int(query["default_samplerate"])
        self.input_samplerate = int(input_samplerate)
        self.block_frames = max(
            1, int(round(self.block_seconds * self.input_samplerate))
        )

    def _callback(self, indata, frames, _time, status):
        if status:
            with self._lock:
                self._status = f"warning: {status!s}"
        chunk = indata.copy().reshape(frames, self.channels)
        if self.channels > 1:
            chunk = chunk.mean(axis=1, keepdims=True)
        chunk = chunk.astype(np.float32)
        try:
            self.queue.put_nowait(chunk.squeeze())
        except queue.Full:
            # Drop chunk if consumer is slow; avoids growing latency.
            pass

    def start(self) -> None:
        with self._lock:
            if self._stream is not None:
                return
            self._status = "starting"
        self._stream = sd.InputStream(
            samplerate=self.input_samplerate,
            blocksize=self.block_frames,
            device=self.device,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        with self._lock:
            self._status = "running"

    def stop(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._status = "stopped"
        if stream is not None:
            stream.stop()
            stream.close()
        # Drain queue to avoid stale data next run
        try:
            while True:
                self.queue.get_nowait()
        except queue.Empty:
            pass

    def read(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @property
    def status(self) -> str:
        with self._lock:
            return self._status


class EmotionStreamProcessor:
    """Bridge microphone chunks into StreamingEAA predictions."""

    def __init__(
        self,
        streamer: MicrophoneStreamer,
        model: StreamingEAA,
        max_history: int = 480,
    ):
        self.streamer = streamer
        self.model = model
        self.max_history = max_history
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._latest: Optional[Dict[str, float]] = None
        self._history: Deque[Dict[str, float]] = deque(maxlen=max_history)
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self.streamer.start()
        self._worker = threading.Thread(
            target=self._loop, name="anger-stream", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.0)
        self.streamer.stop()
        self._worker = None

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            chunk = self.streamer.read(timeout=0.2)
            if chunk is None:
                continue
            # Resample to target sample rate if needed
            if self.streamer.input_samplerate != TARGET_SR:
                from math import gcd

                g = gcd(self.streamer.input_samplerate, TARGET_SR)
                up = TARGET_SR // g
                down = self.streamer.input_samplerate // g
                chunk = resample_poly(chunk, up, down).astype(np.float32)
            result = self.model.step(chunk)
            if result:
                now = time.time()
                enriched = {**result, "timestamp": now}
                with self._lock:
                    self._latest = enriched
                    self._history.append(enriched)

    def latest(self) -> Optional[Dict[str, float]]:
        with self._lock:
            return None if self._latest is None else dict(self._latest)

    def history(self) -> Deque[Dict[str, float]]:
        with self._lock:
            return deque(self._history)

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()
