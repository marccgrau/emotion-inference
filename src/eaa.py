"""EAA (Emotion Audio Assessment) model utilities.

This module provides helpers to load the HuBERT + WavLM + Gemma system
trained with LoRA adapters, along with audio preprocessing and streaming
inference utilities.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import PeftModel
from scipy.signal import resample_poly
from transformers import (
    AutoFeatureExtractor,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_SR = 16000
INSTR = "Describe the speaker's emotion in one word."


# ---------- Audio helpers ----------
def load_wav(path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    """Load a mono waveform at the target sampling rate."""
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target_sr:
        from math import gcd

        g = gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    return x.astype(np.float32)


def normalize_waveform(wav: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-variance normalization with numerical guards."""
    if wav.std() > 1e-6:
        wav = (wav - wav.mean()) / (wav.std() + 1e-7)
    return wav


def load_audio_bytes(data: bytes, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, float]:
    """Decode audio from raw bytes and resample to the target sampling rate."""
    if not data:
        raise ValueError("empty audio payload")
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            wav = f.read(dtype="float32", always_2d=False)
            sr = int(f.samplerate)
    except Exception as exc:
        raise ValueError("unable to decode audio stream") from exc
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    duration = float(len(wav) / sr) if sr > 0 else 0.0
    if sr != target_sr and sr > 0:
        from math import gcd

        g = gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav.astype(np.float32), duration


# ---------- Model modules ----------
class DualCrossAttentionFusion(nn.Module):
    def __init__(
        self, d_sem: int, d_ac: int, d: int, n_heads: int = 4, dropout: float = 0.1
    ):
        super().__init__()
        self.sem_proj = nn.Linear(d_sem, d)
        self.ac_proj = nn.Linear(d_ac, d)
        self.ln_s = nn.LayerNorm(d)
        self.ln_a = nn.LayerNorm(d)
        self.att_sa = nn.MultiheadAttention(
            embed_dim=d, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.att_as = nn.MultiheadAttention(
            embed_dim=d, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.out_proj = nn.Linear(d * 4, d)

    def forward(self, S: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        S_ = self.ln_s(self.sem_proj(S))
        A_ = self.ln_a(self.ac_proj(A))
        T = max(S_.size(1), A_.size(1))
        if S_.size(1) != T:
            S_ = F.pad(S_, (0, 0, 0, T - S_.size(1)))
        if A_.size(1) != T:
            A_ = F.pad(A_, (0, 0, 0, T - A_.size(1)))
        Att_s, _ = self.att_sa(query=S_, key=A_, value=A_)
        Att_a, _ = self.att_as(query=A_, key=S_, value=S_)
        fused = torch.cat([S_, A_, Att_s, Att_a], dim=-1)
        return self.out_proj(fused)


class FusedToLLMTokens(nn.Module):
    def __init__(self, d_in: int, d_llm: int, num_tokens: int = 16):
        super().__init__()
        self.num_tokens = num_tokens
        self.proj = nn.Linear(d_in, d_llm)

    def forward(self, F: torch.Tensor) -> torch.Tensor:
        B, T, _ = F.shape
        splits = torch.linspace(0, T, steps=self.num_tokens + 1, device=F.device).long()
        toks = []
        for i in range(self.num_tokens):
            s, e = splits[i].item(), splits[i + 1].item()
            seg = F[:, s:e, :] if e > s else F[:, -1:, :]
            toks.append(seg.mean(dim=1))
        return self.proj(torch.stack(toks, dim=1))


class EAAEmotionRegressor(nn.Module):
    """Fusion of HuBERT + WavLM features into Gemma for regression."""

    def __init__(
        self,
        sem_model: PeftModel,
        ac_model: PeftModel,
        llm_hidden: int,
        d_sem: int,
        d_ac: int,
        fusion_dim: int = 512,
        n_heads: int = 4,
        num_audio_tokens: int = 16,
        llm: Optional[PeftModel] = None,
    ):
        super().__init__()
        self.sem = sem_model
        self.ac = ac_model
        self.llm = llm
        self.fusion = DualCrossAttentionFusion(
            d_sem=d_sem, d_ac=d_ac, d=fusion_dim, n_heads=n_heads
        )
        self.f2tok = FusedToLLMTokens(
            d_in=fusion_dim, d_llm=llm_hidden, num_tokens=num_audio_tokens
        )
        self.reg_token = nn.Parameter(torch.randn(1, llm_hidden) * 0.02)
        self.reg_head = nn.Sequential(
            nn.Linear(llm_hidden, llm_hidden // 2),
            nn.ReLU(),
            nn.Linear(llm_hidden // 2, 1),
        )

    def _encode_sem(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.sem(input_values=x["input_values"]).last_hidden_state

    def _encode_ac(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.ac(input_values=x["input_values"]).last_hidden_state

    def forward(
        self,
        sem_inputs: Dict[str, torch.Tensor],
        ac_inputs: Dict[str, torch.Tensor],
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = self.reg_token.device
        S = self._encode_sem({k: v.to(device) for k, v in sem_inputs.items()})
        A = self._encode_ac({k: v.to(device) for k, v in ac_inputs.items()})
        fused = self.fusion(S, A)
        audio_tokens = self.f2tok(fused)
        B = audio_tokens.size(0)
        reg = self.reg_token.unsqueeze(0).expand(B, -1, -1)
        if inputs_embeds is None and input_ids is not None:
            txt_embeds = self.llm.get_input_embeddings()(input_ids)
        else:
            txt_embeds = inputs_embeds
        llm_in = torch.cat([reg, txt_embeds, audio_tokens], dim=1)
        out = self.llm(inputs_embeds=llm_in, output_hidden_states=True)
        reg_state = out.hidden_states[-1][:, 0, :]
        return self.reg_head(reg_state).squeeze(-1)


@dataclass
class ModelBundle:
    model: EAAEmotionRegressor
    sem_fe: AutoFeatureExtractor
    ac_fe: AutoFeatureExtractor
    sem_model: PeftModel
    ac_model: PeftModel
    tokenizer: AutoTokenizer
    config: Dict[str, Any]

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device


# ---------- Loader from Hugging Face ----------
def load_eaa_from_hub(
    hf_user: str = "marccgrau",
    sem_base_id: str = "facebook/hubert-base-ls960",
    ac_base_id: str = "microsoft/wavlm-base-plus",
    llm_base_id: str = "google/gemma-3-270m",
    repo_sem_adapter: Optional[str] = None,
    repo_ac_adapter: Optional[str] = None,
    repo_llm_adapter: Optional[str] = None,
    repo_fusion_head: Optional[str] = None,
    trust_remote_code: bool = True,
    device: Optional[torch.device] = None,
) -> ModelBundle:
    """Load the full inference stack from Hugging Face repositories."""

    if repo_sem_adapter is None:
        repo_sem_adapter = f"{hf_user}/EEA_hubert_adapter"
    if repo_ac_adapter is None:
        repo_ac_adapter = f"{hf_user}/EEA_wavlm_adapter"
    if repo_llm_adapter is None:
        repo_llm_adapter = f"{hf_user}/EEA_gemma3_270m_adapter_hubert_wavlm"
    if repo_fusion_head is None:
        repo_fusion_head = f"{hf_user}/EEA_fusion_head_hubert_wavlm"

    device = torch.device(device or DEVICE)

    sem_fe = AutoFeatureExtractor.from_pretrained(sem_base_id)
    ac_fe = AutoFeatureExtractor.from_pretrained(ac_base_id)

    sem_base = AutoModel.from_pretrained(sem_base_id).to(device)
    ac_base = AutoModel.from_pretrained(ac_base_id).to(device)

    sem_model = PeftModel.from_pretrained(sem_base, repo_sem_adapter).to(device).eval()
    ac_model = PeftModel.from_pretrained(ac_base, repo_ac_adapter).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        llm_base_id, trust_remote_code=trust_remote_code
    )
    gemma_base = AutoModelForCausalLM.from_pretrained(
        llm_base_id,
        trust_remote_code=trust_remote_code,
        torch_dtype=(torch.float16 if device.type == "cuda" else torch.float32),
    ).to(device)
    gemma_base.config.use_cache = False
    gemma = PeftModel.from_pretrained(gemma_base, repo_llm_adapter).to(device).eval()

    d_sem = sem_base.config.hidden_size
    d_ac = ac_base.config.hidden_size
    llm_h = gemma.config.hidden_size

    cfg_path = hf_hub_download(repo_id=repo_fusion_head, filename="eaa_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = EAAEmotionRegressor(
        sem_model=sem_model,
        ac_model=ac_model,
        llm_hidden=int(llm_h),
        d_sem=int(d_sem),
        d_ac=int(d_ac),
        fusion_dim=int(cfg.get("fusion_dim", 512)),
        n_heads=int(cfg.get("n_heads", 4)),
        num_audio_tokens=int(cfg.get("num_audio_tokens", 16)),
        llm=gemma,
    ).to(device)
    model.eval()

    fusion_sd_path = hf_hub_download(
        repo_id=repo_fusion_head, filename="fusion_head.pt"
    )
    fusion_sd = torch.load(fusion_sd_path, map_location="cpu")
    if "fusion" in fusion_sd:
        model.fusion.load_state_dict(fusion_sd["fusion"])
    if "f2tok" in fusion_sd:
        model.f2tok.load_state_dict(fusion_sd["f2tok"])
    if "reg_head" in fusion_sd:
        model.reg_head.load_state_dict(fusion_sd["reg_head"])
    if "reg_token" in fusion_sd:
        model.reg_token.data.copy_(fusion_sd["reg_token"].to(device))

    return ModelBundle(
        model=model,
        sem_fe=sem_fe,
        ac_fe=ac_fe,
        sem_model=sem_model,
        ac_model=ac_model,
        tokenizer=tokenizer,
        config=cfg,
    )


# ---------- Inference utilities ----------
def build_prompt(prev_text: str, curr_text: str) -> str:
    prompt = INSTR + "\n"
    if prev_text:
        prompt += f"Previous: {prev_text}\n"
    prompt += f"Current: {curr_text}"
    return prompt


def predict_waveform(
    wav_16k: np.ndarray,
    bundle: ModelBundle,
    use_text: bool = False,
    prev_text: str = "",
    curr_text: str = "",
) -> float:
    """Run regression on a preloaded waveform at TARGET_SR."""
    wav = normalize_waveform(wav_16k)
    prompt = build_prompt(
        prev_text if use_text else "",
        curr_text if use_text else "",
    )

    toks = bundle.tokenizer(
        [prompt], return_tensors="pt", padding=True, truncation=True, max_length=128
    )
    sem_in = bundle.sem_fe(wav, sampling_rate=TARGET_SR, return_tensors="pt")
    ac_in = bundle.ac_fe(wav, sampling_rate=TARGET_SR, return_tensors="pt")
    sem_in = {k: v.to(bundle.device) for k, v in sem_in.items()}
    ac_in = {k: v.to(bundle.device) for k, v in ac_in.items()}

    with torch.no_grad():
        with torch.autocast(
            device_type=bundle.device.type,
            dtype=torch.float16,
            enabled=(bundle.device.type == "cuda"),
        ):
            pred = (
                bundle.model(
                    sem_in, ac_in, input_ids=toks["input_ids"].to(bundle.device)
                )
                .clamp(1.0, 10.0)
                .item()
            )
    return float(pred)


def predict_file(
    wav_path: str,
    bundle: ModelBundle,
    use_text: bool = False,
    prev_text: str = "",
    curr_text: str = "",
) -> float:
    """Run regression on a single audio file."""
    wav = load_wav(wav_path, TARGET_SR)
    return predict_waveform(
        wav,
        bundle=bundle,
        use_text=use_text,
        prev_text=prev_text,
        curr_text=curr_text,
    )


# ---------- Streaming wrapper ----------
@torch.no_grad()
class StreamingEAA:
    def __init__(
        self,
        bundle: ModelBundle,
        window_sec: float = 2.0,
        hop_sec: float = 0.25,
        ema_alpha: float = 0.2,
    ):
        self.bundle = bundle
        self.win = int(window_sec * TARGET_SR)
        self.hop = int(hop_sec * TARGET_SR)
        self.buf = np.zeros(0, dtype=np.float32)
        self.prev_txt = ""
        self._next_idx = 0
        self.ema_alpha = float(ema_alpha)
        self._ema: Optional[float] = None

    def step(
        self, chunk_16k: np.ndarray, curr_text: str = ""
    ) -> Optional[Dict[str, float]]:
        if chunk_16k.ndim == 2:
            chunk_16k = chunk_16k.mean(axis=1)
        chunk_16k = chunk_16k.astype(np.float32)
        self.buf = np.concatenate([self.buf, chunk_16k], axis=0)

        latest: Optional[Dict[str, float]] = None
        while self._next_idx + self.win <= self.buf.shape[0]:
            start = self._next_idx
            end = start + self.win
            wav = normalize_waveform(self.buf[start:end])

            prompt = build_prompt(self.prev_txt, curr_text)
            toks = self.bundle.tokenizer(
                [prompt],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            sem_in = self.bundle.sem_fe(
                wav, sampling_rate=TARGET_SR, return_tensors="pt"
            )
            ac_in = self.bundle.ac_fe(wav, sampling_rate=TARGET_SR, return_tensors="pt")
            sem_in = {k: v.to(self.bundle.device) for k, v in sem_in.items()}
            ac_in = {k: v.to(self.bundle.device) for k, v in ac_in.items()}

            y = (
                self.bundle.model(
                    sem_in, ac_in, input_ids=toks["input_ids"].to(self.bundle.device)
                )
                .clamp(1.0, 10.0)
                .item()
            )
            if self.ema_alpha > 0:
                self._ema = (
                    y
                    if self._ema is None
                    else self.ema_alpha * y + (1 - self.ema_alpha) * self._ema
                )
                ys = float(self._ema)
            else:
                ys = float(y)

            latest = {
                "time_s": float((start + self.win / 2) / TARGET_SR),
                "raw": float(y),
                "smoothed": ys,
            }
            self.prev_txt = curr_text
            self._next_idx += self.hop

        keep_from = max(0, self._next_idx - 2 * self.hop)
        if keep_from > 0:
            self.buf = self.buf[keep_from:]
            self._next_idx = max(0, self._next_idx - keep_from)
        return latest
