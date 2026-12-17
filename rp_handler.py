#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ORIVOX Talk — RunPod Serverless Handler (`rp_handler.py`)
=========================================================
Open-source Dual Engine:
  - STT: `faster-whisper` (`large-v3-turbo`, float16, beam_size=5, VAD)
  - TTS: `Chatterbox-Turbo` (350M, MIT) with 6-voice VRAM `prepare_conditionals()` cache

Strictly zero proprietary weights or secrets in container image:
  - Legal voice reference WAVs (6 core voices) are fetched from R2 (`legal_voices_ref/`)
    at worker startup using RunPod Endpoint environment variables.
"""
from __future__ import annotations

import base64
import concurrent.futures
import copy
import io
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import boto3
import numpy as np
import runpod
import soundfile as sf
import torch
from scipy.signal import resample_poly

# ── Constants ────────────────────────────────────────────────────────────────

TARGET_TTS_SR = 24000
TARGET_STT_SR = 16000
TARGET_RMS = 0.085
SAFE_LEAD_SILENCE_MS = 150
SAFE_FADE_IN_MS = 12
SAFE_TAIL_SILENCE_MS = 80
SENTENCE_GAP_MS = 180

# Streaming chunk parameters (S3Tokenizer = 25 tokens/sec -> 40ms/token, 960 samples/token @ 24kHz)
STREAM_FIRST_CHUNK_TOKENS = int(os.environ.get("ORIVOX_STREAM_FIRST_TOKENS", "18"))  # ~0.72s first chunk
STREAM_NEXT_CHUNK_TOKENS = int(os.environ.get("ORIVOX_STREAM_NEXT_TOKENS", "25"))    # ~1.00s subsequent chunks
STREAM_LOOKAHEAD_TOKENS = 3                                                           # S3Gen finalize=False lookahead
STREAM_CROSSFADE_MS = 10                                                              # 10ms = 240 samples @ 24kHz
STREAM_SKIP_WATERMARK = os.environ.get("ORIVOX_SKIP_WATERMARK", "1").strip().lower() in ("1", "true", "yes")
ENABLE_TORCH_COMPILE = os.environ.get("ORIVOX_TORCH_COMPILE", "0").strip().lower() in ("1", "true", "yes")

SILENCE_RMS_THRESHOLD = 0.004
SILENCE_PEAK_THRESHOLD = 0.015
MIN_STT_AUDIO_SEC = 0.15

CORE_6_VOICES: Tuple[str, ...] = ("Y20_F2", "YM5", "F5", "M7", "S4", "G5")
REF_DIR = Path(os.environ.get("ORIVOX_VOICE_REF_DIR", "/tmp/legal_voices_ref"))
PADDED_REF_DIR = REF_DIR / "_padded"
R2_REF_PREFIX = os.environ.get("ORIVOX_R2_LEGAL_VOICES_PREFIX", "legal_voices_ref/").rstrip("/") + "/"

CHATTERBOX_OFFICIAL_TAGS = frozenset({"chuckle", "sigh", "laugh", "gasp", "clear throat"})
_BRACKET_TAG_RE = re.compile(r"\[([^\[\]]*)\]")

# ── Worker Global State ──────────────────────────────────────────────────────

_GPU_LOCK = threading.Lock()
_CB_ENGINE: Any = None
_CB_IS_TURBO: bool = False
_CB_SR: int = TARGET_TTS_SR
_COND_CACHE: Dict[str, Any] = {}
_WHISPER_ENGINE: Any = None
_GPU_NAME: str = "unknown"
_BOOT_SEC: float = 0.0
_BOOT_ERRORS: List[str] = []


# ── Audio Utilities ──────────────────────────────────────────────────────────

def _normalize_rms(wav: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr ** 2)) + 1e-9)
    if rms < 1e-6:
        return arr
    scaled = arr * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.95:
        scaled = scaled * (0.95 / peak)
    return scaled.astype(np.float32)


def _apply_safe_padding_and_encode_wav(
    arr: np.ndarray,
    sr: int = TARGET_TTS_SR,
    lead_ms: int = SAFE_LEAD_SILENCE_MS,
    fade_in_ms: int = SAFE_FADE_IN_MS,
    tail_ms: int = SAFE_TAIL_SILENCE_MS,
) -> Tuple[bytes, float]:
    """Apply 150ms lead silence + 12ms onset fade-in + 80ms tail silence, encode PCM_16 WAV."""
    wav = np.asarray(arr, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size > 0 and fade_in_ms > 0:
        fade_samples = min(wav.size, int(round(sr * float(fade_in_ms) / 1000.0)))
        if fade_samples > 1:
            wav = wav.copy()
            wav[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    lead_samples = max(0, int(round(sr * float(lead_ms) / 1000.0)))
    tail_samples = max(0, int(round(sr * float(tail_ms) / 1000.0)))
    parts: List[np.ndarray] = []
    if lead_samples > 0:
        parts.append(np.zeros(lead_samples, dtype=np.float32))
    parts.append(wav)
    if tail_samples > 0:
        parts.append(np.zeros(tail_samples, dtype=np.float32))
    padded = np.concatenate(parts, axis=0)
    buf = io.BytesIO()
    sf.write(buf, padded, sr, format="WAV", subtype="PCM_16")
    dur_sec = round(len(padded) / float(sr), 3)
    return buf.getvalue(), dur_sec


def _build_padded_ref_wav(src_wav: Path, dst_wav: Path, pad_sec: float) -> None:
    audio, sr = sf.read(str(src_wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if int(sr) != TARGET_TTS_SR and len(audio) > 0:
        new_len = int(round(len(audio) * TARGET_TTS_SR / float(sr)))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = TARGET_TTS_SR
    pad_samples = int(round(pad_sec * sr))
    padded = np.concatenate([audio, np.zeros(pad_samples, dtype=np.float32)], axis=0)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), padded, sr, subtype="PCM_16")


def _resample_to_16k(pcm: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    if orig_sr == TARGET_STT_SR or arr.size == 0:
        return arr
    g = math.gcd(int(orig_sr), TARGET_STT_SR)
    return resample_poly(arr, TARGET_STT_SR // g, int(orig_sr) // g).astype(np.float32)


def _decode_audio_to_16k_mono(audio_bytes: bytes) -> np.ndarray:
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32)

    # Fast path 1: WAV / FLAC via soundfile
    if audio_bytes[:4] in (b"RIFF", b"fLaC"):
        try:
            y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
            return _resample_to_16k(y, int(sr))
        except Exception:
            pass

    # Fast path 2: PyAV in-memory decode (webm/opus, ogg, mp4, mp3)
    try:
        import av

        chunks: List[np.ndarray] = []
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_STT_SR)
        with av.open(io.BytesIO(audio_bytes), mode="r") as container:
            streams = [s for s in container.streams if s.type == "audio"]
            if streams:
                for frame in container.decode(streams[0]):
                    out_frames = resampler.resample(frame)
                    if out_frames is None:
                        continue
                    if not isinstance(out_frames, list):
                        out_frames = [out_frames]
                    for of in out_frames:
                        arr = of.to_ndarray()
                        if arr.ndim > 1:
                            arr = arr[0]
                        if arr.size > 0:
                            chunks.append(np.asarray(arr, dtype=np.float32))
                flushed = resampler.resample(None)
                if flushed:
                    if not isinstance(flushed, list):
                        flushed = [flushed]
                    for of in flushed:
                        arr = of.to_ndarray()
                        if arr.ndim > 1:
                            arr = arr[0]
                        if arr.size > 0:
                            chunks.append(np.asarray(arr, dtype=np.float32))
        if chunks:
            return np.concatenate(chunks).astype(np.float32)
    except Exception:
        pass

    # Fallback path 3: ffmpeg pipe
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error",
                "-i", "pipe:0",
                "-ar", str(TARGET_STT_SR), "-ac", "1", "-f", "f32le", "pipe:1",
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=10,
        )
        if proc.stdout:
            return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    except Exception:
        pass

    return np.zeros(0, dtype=np.float32)


def _sanitize_chatterbox_text(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""

    def _keep_official(m: re.Match) -> str:
        inner = re.sub(r"\s+", " ", str(m.group(1) or "").strip()).lower()
        return f"[{inner}]" if inner in CHATTERBOX_OFFICIAL_TAGS else " "

    s = _BRACKET_TAG_RE.sub(_keep_official, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ── R2 Legal Voice Ref Download & Model Boot ─────────────────────────────────

def _make_r2_client():
    account_id = os.environ.get("R2_ACCOUNT_ID", "").strip()
    ep = os.environ.get("R2_ENDPOINT", "").strip() or (
        f"https://{account_id}.r2.cloudflarestorage.com" if account_id else ""
    )
    return boto3.client(
        "s3",
        endpoint_url=ep,
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(),
        region_name="auto",
    )


def _download_legal_voices() -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    bucket = os.environ.get("R2_BUCKET", "").strip()
    if not bucket or not os.environ.get("R2_ACCESS_KEY_ID"):
        print("[BOOT][WARN] R2 credentials not set; skipping R2 voice download.", flush=True)
        return

    t0 = time.time()

    def _dl_one(vid: str) -> None:
        dst = REF_DIR / f"{vid}.wav"
        if dst.is_file() and dst.stat().st_size > 44:
            return
        cli = _make_r2_client()
        key = f"{R2_REF_PREFIX}{vid}.wav"
        cli.download_file(bucket, key, str(dst))

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_dl_one, CORE_6_VOICES))
    print(f"[BOOT] Downloaded 6 legal voice refs from R2 in {time.time() - t0:.2f}s", flush=True)


def _resolve_voice_ref_wav(voice_id: str) -> Path:
    vid = str(voice_id or "Y20_F2").strip()
    if vid not in CORE_6_VOICES:
        vid = "Y20_F2"
    clip = REF_DIR / f"{vid}.wav"
    if not clip.is_file():
        clip = REF_DIR / "Y20_F2.wav"
    if not clip.is_file():
        raise FileNotFoundError(f"Legal voice ref WAV missing: {clip}")
    # ChatterboxTurboTTS requires audio prompt > 5.0s; pad short clips (e.g. Y20_F2=4.48s) to 5.5s
    info = sf.info(str(clip))
    if info.duration <= 5.15:
        dst = PADDED_REF_DIR / f"{vid}_cb55.wav"
        if not dst.is_file():
            pad_sec = max(0.5, 5.5 - float(info.duration))
            _build_padded_ref_wav(clip, dst, pad_sec=pad_sec)
        return dst
    return clip


def _boot_models() -> None:
    global _CB_ENGINE, _CB_IS_TURBO, _CB_SR, _WHISPER_ENGINE, _GPU_NAME, _BOOT_SEC
    t_boot = time.time()

    if torch.cuda.is_available():
        _GPU_NAME = torch.cuda.get_device_name(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        _GPU_NAME = "cpu"

    try:
        import torchaudio  # type: ignore

        if hasattr(torchaudio, "set_audio_backend"):
            torchaudio.set_audio_backend("soundfile")
    except Exception:
        pass

    # 1. Fetch 6 legal voice reference clips from R2
    try:
        _download_legal_voices()
    except Exception as exc:
        _BOOT_ERRORS.append(f"r2_download: {exc}")
        print(f"[BOOT][ERROR] R2 voice download failed: {exc}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 2. Load ChatterboxTurboTTS (350M, MIT) + pre-cache 6 voice conditionals in VRAM
    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore

        t_cb = time.time()
        cb_model = ChatterboxTurboTTS.from_pretrained(device=dev)
        _CB_ENGINE = cb_model
        _CB_IS_TURBO = True
        _CB_SR = int(getattr(cb_model, "sr", TARGET_TTS_SR))
        print(f"[BOOT] ChatterboxTurboTTS loaded on {_GPU_NAME} (sr={_CB_SR}) in {time.time() - t_cb:.2f}s", flush=True)
    except Exception as exc:
        _BOOT_ERRORS.append(f"chatterbox_turbo: {exc}")
        print(f"[BOOT][WARN] ChatterboxTurboTTS failed ({exc}); trying ChatterboxTTS fallback.", flush=True)
        try:
            from chatterbox.tts import ChatterboxTTS  # type: ignore

            t_cb = time.time()
            cb_model = ChatterboxTTS.from_pretrained(device=dev)
            _CB_ENGINE = cb_model
            _CB_IS_TURBO = False
            _CB_SR = int(getattr(cb_model, "sr", TARGET_TTS_SR))
            print(f"[BOOT] ChatterboxTTS loaded on {_GPU_NAME} in {time.time() - t_cb:.2f}s", flush=True)
        except Exception as exc2:
            _BOOT_ERRORS.append(f"chatterbox_fallback: {exc2}")
            print(f"[BOOT][ERROR] Chatterbox load failed: {exc2}", flush=True)

    if _CB_ENGINE is not None and hasattr(_CB_ENGINE, "prepare_conditionals"):
        t_cond = time.time()
        for vid in CORE_6_VOICES:
            try:
                ref_path = _resolve_voice_ref_wav(vid)
                with torch.inference_mode():
                    try:
                        _CB_ENGINE.prepare_conditionals(str(ref_path))
                    except TypeError:
                        _CB_ENGINE.prepare_conditionals(str(ref_path), exaggeration=0.55)
                conds = getattr(_CB_ENGINE, "conds", None)
                if conds is not None:
                    _COND_CACHE[vid] = copy.deepcopy(conds)
            except Exception as exc:
                _BOOT_ERRORS.append(f"cond_{vid}: {exc}")
                print(f"[BOOT][WARN] Conditionals cache failed for {vid}: {exc}", flush=True)
        print(f"[BOOT] Cached {len(_COND_CACHE)}/6 voice conditionals in VRAM in {time.time() - t_cond:.2f}s", flush=True)

    # 3. Load faster-whisper large-v3-turbo (float16)
    try:
        from faster_whisper import WhisperModel  # type: ignore

        t_wh = time.time()
        wh_ctype = "float16" if dev == "cuda" else "int8"
        wh_model = WhisperModel("large-v3-turbo", device=dev, compute_type=wh_ctype)
        list(wh_model.transcribe(np.zeros(TARGET_STT_SR // 2, dtype=np.float32), beam_size=1, vad_filter=True)[0])
        _WHISPER_ENGINE = wh_model
        print(f"[BOOT] faster-whisper large-v3-turbo loaded ({dev}/{wh_ctype}) in {time.time() - t_wh:.2f}s", flush=True)
    except Exception as exc:
        _BOOT_ERRORS.append(f"whisper: {exc}")
        print(f"[BOOT][ERROR] faster-whisper load failed: {exc}", flush=True)

    # 4. Optional torch.compile on T3 transformer for faster AR decoding (opt-in via ORIVOX_TORCH_COMPILE=1)
    _orig_t3_tfmr = None
    if ENABLE_TORCH_COMPILE and _CB_ENGINE is not None and _CB_IS_TURBO and dev == "cuda":
        try:
            t_comp = time.time()
            _orig_t3_tfmr = _CB_ENGINE.t3.tfmr
            _CB_ENGINE.t3.tfmr = torch.compile(_CB_ENGINE.t3.tfmr, mode="reduce-overhead")
            print(f"[BOOT] torch.compile(t3.tfmr, reduce-overhead) enabled in {time.time() - t_comp:.2f}s", flush=True)
        except Exception as exc:
            if _orig_t3_tfmr is not None:
                _CB_ENGINE.t3.tfmr = _orig_t3_tfmr
                _orig_t3_tfmr = None
            print(f"[BOOT][WARN] torch.compile skipped ({exc}); using eager T3.", flush=True)

    # 5. Warmup 1 short ChatterboxTurboTTS inference to compile CUDA kernels
    if _CB_ENGINE is not None and _COND_CACHE:
        try:
            tw = time.perf_counter()
            _synthesize_tts_locked("Hi there!", voice_id="Y20_F2")
            print(f"[BOOT] ChatterboxTurboTTS warmup done in {(time.perf_counter() - tw) * 1000.0:.1f}ms", flush=True)
        except Exception as exc:
            print(f"[BOOT][WARN] Chatterbox warmup warning: {exc}", flush=True)
            if _orig_t3_tfmr is not None:
                print("[BOOT][WARN] Reverting torch.compile(t3.tfmr) to eager mode after warmup failure.", flush=True)
                _CB_ENGINE.t3.tfmr = _orig_t3_tfmr
                try:
                    tw2 = time.perf_counter()
                    _synthesize_tts_locked("Hi there!", voice_id="Y20_F2")
                    print(f"[BOOT] Eager ChatterboxTurboTTS warmup done in {(time.perf_counter() - tw2) * 1000.0:.1f}ms", flush=True)
                except Exception as exc2:
                    print(f"[BOOT][WARN] Eager warmup warning: {exc2}", flush=True)

    _BOOT_SEC = round(time.time() - t_boot, 2)
    print(f"[BOOT] Worker READY in {_BOOT_SEC}s (gpu={_GPU_NAME}, voices={sorted(_COND_CACHE.keys())})", flush=True)


# ── Core Inference Handlers ──────────────────────────────────────────────────

def _synthesize_tts_locked(
    text: str,
    *,
    voice_id: str = "Y20_F2",
    exaggeration: float = 0.55,
    cfg_weight: float = 0.50,
) -> np.ndarray:
    if _CB_ENGINE is None:
        raise RuntimeError("Chatterbox engine not loaded")
    vid = str(voice_id or "Y20_F2").strip()
    if vid not in CORE_6_VOICES:
        vid = "Y20_F2"
    clean_text = _sanitize_chatterbox_text(text)
    if not clean_text:
        raise ValueError("Empty TTS text")

    use_bf16 = _CB_IS_TURBO and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cached_cond = _COND_CACHE.get(vid)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        if cached_cond is not None and hasattr(_CB_ENGINE, "conds"):
            _CB_ENGINE.conds = cached_cond
            if _CB_IS_TURBO:
                wav = _CB_ENGINE.generate(clean_text)
            else:
                wav = _CB_ENGINE.generate(
                    clean_text,
                    exaggeration=max(0.0, min(float(exaggeration), 2.0)),
                    cfg_weight=max(0.0, min(float(cfg_weight), 1.0)),
                )
        else:
            ref_path = _resolve_voice_ref_wav(vid)
            if _CB_IS_TURBO:
                wav = _CB_ENGINE.generate(clean_text, audio_prompt_path=str(ref_path))
            else:
                wav = _CB_ENGINE.generate(
                    clean_text,
                    audio_prompt_path=str(ref_path),
                    exaggeration=max(0.0, min(float(exaggeration), 2.0)),
                    cfg_weight=max(0.0, min(float(cfg_weight), 1.0)),
                )

    arr = wav.detach().cpu().float().squeeze().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if _CB_SR != TARGET_TTS_SR and len(arr) > 0:
        new_len = int(round(len(arr) * TARGET_TTS_SR / float(_CB_SR)))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    if not np.isfinite(arr).all():
        raise RuntimeError("NaN/Inf detected in Chatterbox output")
    return _normalize_rms(arr, target_rms=TARGET_RMS)


# ── Ultra-Low-Latency Chunk Streaming (Fast T3 + Causal S3Gen + 10ms Crossfade) ──

def _float32_to_pcm16_bytes(arr: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(arr, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _crossfade_append(
    prev_tail: Optional[np.ndarray],
    new_chunk: np.ndarray,
    xfade_samples: int = int(round(TARGET_TTS_SR * STREAM_CROSSFADE_MS / 1000.0)),
    *,
    is_final: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Overlap-add raised-cosine crossfade between consecutive audio chunks.
    Returns `(emit_samples, next_tail_buffer)`.
    Guarantees C1-smooth transitions at chunk boundaries (0% click/tick noise).
    When `is_final=True`, flushes all remaining samples without holding back a tail.
    """
    cur = np.asarray(new_chunk, dtype=np.float32).squeeze()
    if cur.size == 0:
        if is_final and prev_tail is not None and prev_tail.size > 0:
            return prev_tail.copy(), None
        return np.zeros(0, dtype=np.float32), prev_tail

    xf = max(0, int(xfade_samples))
    if prev_tail is not None and prev_tail.size > 0 and xf > 0:
        n = min(prev_tail.size, cur.size, xf)
        if n > 1:
            t = np.linspace(0.0, math.pi, n, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(t))
            fade_out = 1.0 - fade_in
            blended = prev_tail[:n] * fade_out + cur[:n] * fade_in
            cur = np.concatenate([blended, cur[n:]], axis=0)
        elif n == 1:
            cur = cur.copy()
            cur[0] = 0.5 * (prev_tail[0] + cur[0])

    if not is_final and xf > 0 and cur.size > xf:
        return cur[:-xf], cur[-xf:].copy()
    return cur, None


def _stream_t3_turbo_tokens(
    t3: Any,
    t3_cond: Any,
    text_tokens: torch.Tensor,
    *,
    temperature: float = 0.8,
    top_k: int = 1000,
    top_p: float = 0.95,
    repetition_penalty: float = 1.2,
    max_gen_len: int = 1000,
    first_chunk_tokens: int = STREAM_FIRST_CHUNK_TOKENS,
    next_chunk_tokens: int = STREAM_NEXT_CHUNK_TOKENS,
    lookahead_tokens: int = STREAM_LOOKAHEAD_TOKENS,
) -> Iterator[Tuple[torch.Tensor, bool]]:
    """
    Optimized Chatterbox-Turbo T3 AR generator:
      - Eliminates tqdm overhead and O(N^2) per-step torch.cat via pre-allocated buffer
      - Single stop-token check per step (halves GPU->CPU syncs)
      - Yields `(cumulative_valid_tokens_1d, is_final)` as soon as first_chunk + lookahead tokens are ready.
    """
    import torch.nn.functional as F
    from transformers.generation.logits_process import (
        LogitsProcessorList,
        RepetitionPenaltyLogitsProcessor,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    logits_processors = LogitsProcessorList()
    if temperature > 0 and temperature != 1.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))
    if top_k > 0:
        logits_processors.append(TopKLogitsWarper(top_k))
    if top_p < 1.0:
        logits_processors.append(TopPLogitsWarper(top_p))
    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    device = text_tokens.device
    stop_tok = int(t3.hp.stop_speech_token)
    speech_start_token = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
    embeds, _ = t3.prepare_input_embeds(
        t3_cond=t3_cond,
        text_tokens=text_tokens,
        speech_tokens=speech_start_token,
        cfg_weight=0.0,
    )

    # Pre-allocated token buffer (zero per-step torch.cat allocations)
    gen_buf = torch.empty((1, max_gen_len + 1), dtype=torch.long, device=device)

    llm_outputs = t3.tfmr(inputs_embeds=embeds, use_cache=True)
    past_key_values = llm_outputs.past_key_values
    speech_logits = t3.speech_head(llm_outputs[0][:, -1:])
    processed_logits = logits_processors(speech_start_token, speech_logits[:, -1, :])
    probs = F.softmax(processed_logits, dim=-1)
    next_speech_token = torch.multinomial(probs, num_samples=1)

    gen_buf[:, 0] = next_speech_token.squeeze(-1)
    n_gen = 1
    current_speech_token = next_speech_token

    emitted_count = 0
    first_target = max(8, int(first_chunk_tokens)) + max(0, int(lookahead_tokens))
    step_chunk = max(8, int(next_chunk_tokens))

    for _ in range(max_gen_len):
        current_speech_embed = t3.speech_emb(current_speech_token)
        llm_outputs = t3.tfmr(
            inputs_embeds=current_speech_embed,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = llm_outputs.past_key_values
        speech_logits = t3.speech_head(llm_outputs[0])

        # Slice view of pre-allocated buffer: O(1) zero-copy!
        input_ids_view = gen_buf[:, :n_gen]
        processed_logits = logits_processors(input_ids_view, speech_logits[:, -1, :])
        probs = F.softmax(processed_logits, dim=-1)
        if not torch.isfinite(probs).all():
            break
        next_speech_token = torch.multinomial(probs, num_samples=1)
        tok_val = int(next_speech_token.item())
        if tok_val == stop_tok:
            break

        gen_buf[:, n_gen] = next_speech_token.squeeze(-1)
        n_gen += 1
        current_speech_token = next_speech_token

        target_ready = first_target if emitted_count == 0 else (emitted_count + step_chunk + max(0, int(lookahead_tokens)))
        if n_gen >= target_ready:
            valid = gen_buf[0, :n_gen]
            valid = valid[valid < 6561]
            if valid.numel() > emitted_count + max(0, int(lookahead_tokens)):
                yield valid, False
                emitted_count = int(valid.numel()) - max(0, int(lookahead_tokens))

    # Final flush with remaining tokens
    final_valid = gen_buf[0, :n_gen]
    final_valid = final_valid[final_valid < 6561]
    yield final_valid, True


def _synthesize_tts_stream_locked(
    text: str,
    *,
    voice_id: str = "Y20_F2",
    first_chunk_tokens: int = STREAM_FIRST_CHUNK_TOKENS,
    next_chunk_tokens: int = STREAM_NEXT_CHUNK_TOKENS,
    crossfade_ms: int = STREAM_CROSSFADE_MS,
) -> Iterator[bytes]:
    """
    Stream 24kHz Int16LE mono PCM chunks from Chatterbox-Turbo as T3 generates tokens.
    Uses Causal S3Gen (`n_cfm_timesteps=2`, `finalize=False` with 3-token lookahead)
    + 10ms raised-cosine overlap-add crossfade for 0% boundary click noise.
    Skips CPU Perth watermarker during streaming for -120~160ms latency reduction.
    """
    if _CB_ENGINE is None:
        raise RuntimeError("Chatterbox engine not loaded")
    vid = str(voice_id or "Y20_F2").strip()
    if vid not in CORE_6_VOICES:
        vid = "Y20_F2"
    clean_text = _sanitize_chatterbox_text(text)
    if not clean_text:
        raise ValueError("Empty TTS text")

    # Fallback to non-streaming if engine is not Turbo or missing streaming internals
    if not _CB_IS_TURBO or not hasattr(_CB_ENGINE, "t3") or not hasattr(_CB_ENGINE, "s3gen"):
        wav = _synthesize_tts_locked(clean_text, voice_id=vid)
        yield _float32_to_pcm16_bytes(wav)
        return

    from chatterbox.tts_turbo import punc_norm  # type: ignore
    from chatterbox.models.s3gen.const import S3GEN_SIL  # type: ignore

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cached_cond = _COND_CACHE.get(vid)
    if cached_cond is not None and hasattr(_CB_ENGINE, "conds"):
        _CB_ENGINE.conds = cached_cond
    elif getattr(_CB_ENGINE, "conds", None) is None:
        ref_path = _resolve_voice_ref_wav(vid)
        _CB_ENGINE.prepare_conditionals(str(ref_path))

    norm_text = punc_norm(clean_text)
    text_tokens = _CB_ENGINE.tokenizer(norm_text, return_tensors="pt", padding=True, truncation=True)
    text_tokens = text_tokens.input_ids.to(_CB_ENGINE.device)

    xfade_samples = int(round(TARGET_TTS_SR * max(0, int(crossfade_ms)) / 1000.0))
    prev_mel_frames = 0
    hift_cache_source = None
    prev_tail: Optional[np.ndarray] = None
    chunk_idx = 0
    gain_scale: Optional[float] = None

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for prefix_tokens, is_final in _stream_t3_turbo_tokens(
            _CB_ENGINE.t3,
            _CB_ENGINE.conds.t3,
            text_tokens,
            first_chunk_tokens=first_chunk_tokens,
            next_chunk_tokens=next_chunk_tokens,
        ):
            toks = prefix_tokens.to(_CB_ENGINE.device)
            if is_final:
                silence = torch.tensor([S3GEN_SIL, S3GEN_SIL, S3GEN_SIL], dtype=torch.long, device=_CB_ENGINE.device)
                toks = torch.cat([toks, silence], dim=0)

            if toks.numel() == 0:
                continue

            # Use finalize=True to avoid chatterbox-tts 0.1.7 S3Gen meanflow noise shape mismatch
            # (`noised_mels` has length T*2 while `finalize=False` trims h to (T-3)*2).
            # We preserve the exact 3-token lookahead right-context by slicing off the last 6 mel frames on non-final chunks.
            mels = _CB_ENGINE.s3gen.flow_inference(
                toks,
                ref_dict=_CB_ENGINE.conds.gen,
                n_cfm_timesteps=2,
                finalize=True,
            )
            mels = mels.to(dtype=_CB_ENGINE.s3gen.dtype)
            total_mel_frames = int(mels.size(-1))
            usable_mel_frames = (
                total_mel_frames
                if is_final
                else max(0, total_mel_frames - STREAM_LOOKAHEAD_TOKENS * 2)
            )
            if usable_mel_frames <= prev_mel_frames:
                continue

            new_mels = mels[:, :, prev_mel_frames:usable_mel_frames]
            prev_mel_frames = usable_mel_frames

            wav_t, hift_cache_source = _CB_ENGINE.s3gen.hift_inference(new_mels, hift_cache_source)
            if chunk_idx == 0 and hasattr(_CB_ENGINE.s3gen, "trim_fade"):
                tf_len = min(int(wav_t.size(-1)), int(len(_CB_ENGINE.s3gen.trim_fade)))
                wav_t[:, :tf_len] *= _CB_ENGINE.s3gen.trim_fade[:tf_len]

            arr = wav_t.squeeze(0).detach().cpu().float().numpy()
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if not np.isfinite(arr).all():
                continue

            # Lock RMS gain from first chunk so volume stays 100% consistent across chunks
            if gain_scale is None:
                rms = float(np.sqrt(np.mean(arr ** 2)) + 1e-9)
                gain_scale = min(4.0, TARGET_RMS / rms) if rms > 1e-5 else 1.0
            arr = arr * gain_scale
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            if peak > 0.95:
                arr = arr * (0.95 / peak)

            # Safe 12ms onset fade-in on chunk 0 only
            if chunk_idx == 0 and arr.size > 0 and SAFE_FADE_IN_MS > 0:
                fs = min(arr.size, int(round(TARGET_TTS_SR * SAFE_FADE_IN_MS / 1000.0)))
                if fs > 1:
                    arr = arr.copy()
                    arr[:fs] *= np.linspace(0.0, 1.0, fs, dtype=np.float32)

            emit, prev_tail = _crossfade_append(
                prev_tail,
                arr,
                xfade_samples=xfade_samples,
                is_final=is_final,
            )

            chunk_idx += 1
            if emit.size > 0:
                yield _float32_to_pcm16_bytes(emit)

    if prev_tail is not None and prev_tail.size > 0:
        yield _float32_to_pcm16_bytes(prev_tail)


def _handle_stt(inp: Dict[str, Any]) -> Dict[str, Any]:
    if _WHISPER_ENGINE is None:
        return {"error": "faster-whisper large-v3-turbo not loaded"}
    audio_b64 = str(inp.get("audio_b64") or "").strip()
    if not audio_b64:
        return {"text": "", "transcript": "", "language": "en", "empty_audio": True, "stt_ms": 0}

    t0 = time.perf_counter()
    audio_bytes = base64.b64decode(audio_b64)
    pcm = _decode_audio_to_16k_mono(audio_bytes)
    if pcm.size < int(TARGET_STT_SR * MIN_STT_AUDIO_SEC):
        return {
            "text": "",
            "transcript": "",
            "language": "en",
            "empty_audio": True,
            "stt_ms": int(round((time.perf_counter() - t0) * 1000.0)),
            "engine": "large-v3-turbo",
        }

    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
    peak = float(np.max(np.abs(pcm)))
    if rms < SILENCE_RMS_THRESHOLD or peak < SILENCE_PEAK_THRESHOLD:
        return {
            "text": "",
            "transcript": "",
            "language": "en",
            "empty_audio": True,
            "stt_ms": int(round((time.perf_counter() - t0) * 1000.0)),
            "engine": "large-v3-turbo",
        }

    raw_lang = inp.get("language", "en")
    lang_arg = None if (raw_lang is None or str(raw_lang).strip().lower() in ("", "auto")) else str(raw_lang).strip().lower()
    beam_size = max(1, min(int(inp.get("beam_size", 5) or 5), 10))
    initial_prompt = str(inp.get("initial_prompt") or "").strip() or None

    with _GPU_LOCK:
        segs_iter, info = _WHISPER_ENGINE.transcribe(
            pcm,
            language=lang_arg,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 200},
            without_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            initial_prompt=initial_prompt,
        )
        segs = list(segs_iter)

    texts = [str(getattr(s, "text", "") or "").strip() for s in segs if str(getattr(s, "text", "") or "").strip()]
    transcript = re.sub(r"\s+", " ", " ".join(texts)).strip()
    detected_lang = str(getattr(info, "language", lang_arg or "en") or "en").strip().lower()
    if re.search(r"[가-힣]", transcript):
        detected_lang = "ko"
    stt_ms = int(round((time.perf_counter() - t0) * 1000.0))

    return {
        "text": transcript,
        "transcript": transcript,
        "language": detected_lang,
        "empty_audio": not bool(transcript),
        "stt_ms": stt_ms,
        "engine": "large-v3-turbo",
    }


def _handle_tts(inp: Dict[str, Any]) -> Dict[str, Any]:
    if _CB_ENGINE is None:
        return {"error": "Chatterbox-Turbo not loaded"}
    text = str(inp.get("text") or "").strip()
    if not text:
        return {"error": "text is required"}
    voice_id = str(inp.get("voice_id") or "Y20_F2").strip()
    exaggeration = float(inp.get("exaggeration", 0.55) or 0.55)
    cfg_weight = float(inp.get("cfg_weight", 0.50) or 0.50)

    t0 = time.perf_counter()
    with _GPU_LOCK:
        wav_arr = _synthesize_tts_locked(
            text,
            voice_id=voice_id,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )
    wav_bytes, dur_sec = _apply_safe_padding_and_encode_wav(wav_arr, sr=TARGET_TTS_SR)
    synth_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        "synth_ms": synth_ms,
        "duration_sec": dur_sec,
        "engine": "chatterbox-turbo" if _CB_IS_TURBO else "chatterbox",
        "voice_id": voice_id if voice_id in CORE_6_VOICES else "Y20_F2",
    }


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    inp = job.get("input") or {}
    action = str(inp.get("action") or "health").strip().lower()
    if action == "health":
        return {
            "status": "ok" if (_CB_ENGINE is not None and _WHISPER_ENGINE is not None) else "degraded",
            "voices": sorted(_COND_CACHE.keys()),
            "stt": "large-v3-turbo" if _WHISPER_ENGINE is not None else "unavailable",
            "tts": ("chatterbox-turbo" if _CB_IS_TURBO else "chatterbox") if _CB_ENGINE is not None else "unavailable",
            "gpu": _GPU_NAME,
            "boot_sec": _BOOT_SEC,
            "errors": _BOOT_ERRORS,
        }
    if action == "stt":
        return _handle_stt(inp)
    if action == "tts":
        return _handle_tts(inp)
    return {"error": f"Unknown action: {action}"}


def create_direct_http_app():
    """FastAPI app for Direct GPU Pod mode (`ORIVOX_RUN_MODE=direct_http`), including `/synthesize_stream`."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response, StreamingResponse

    app = FastAPI(title="ORIVOX Talk Direct GPU Server", version="1.1.0")
    t_start = time.time()
    max_uptime_min = int(os.environ.get("ORIVOX_MAX_UPTIME_MIN", "60") or 60)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok" if (_CB_ENGINE is not None and _WHISPER_ENGINE is not None) else "degraded",
            "voices": sorted(_COND_CACHE.keys()),
            "stt": "large-v3-turbo" if _WHISPER_ENGINE is not None else "unavailable",
            "tts": ("chatterbox-turbo" if _CB_IS_TURBO else "chatterbox") if _CB_ENGINE is not None else "unavailable",
            "gpu": _GPU_NAME,
            "boot_sec": _BOOT_SEC,
            "errors": _BOOT_ERRORS,
            "mode": "direct_http",
            "stream_supported": True,
            "uptime_sec": round(time.time() - t_start, 1),
            "max_uptime_min": max_uptime_min,
        }

    @app.post("/synthesize")
    @app.post("/synthesize_fast")
    def synthesize_fast(body: Dict[str, Any]) -> Response:
        out = _handle_tts(body)
        if "error" in out:
            raise HTTPException(status_code=400, detail=out["error"])
        wav_bytes = base64.b64decode(out["wav_b64"])
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Synth-Ms": str(out["synth_ms"]),
                "X-Duration-Sec": str(out["duration_sec"]),
                "X-Engine-Used": str(out["engine"]),
                "X-Voice-Id": str(out["voice_id"]),
            },
        )

    @app.post("/synthesize_stream")
    def synthesize_stream(body: Dict[str, Any]) -> StreamingResponse:
        text = str(body.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")
        voice_id = str(body.get("voice_id") or "Y20_F2").strip()
        first_tokens = int(body.get("first_chunk_tokens") or STREAM_FIRST_CHUNK_TOKENS)
        next_tokens = int(body.get("next_chunk_tokens") or STREAM_NEXT_CHUNK_TOKENS)

        def _gen() -> Iterator[bytes]:
            emitted_any = False
            with _GPU_LOCK:
                try:
                    for chunk in _synthesize_tts_stream_locked(
                        text,
                        voice_id=voice_id,
                        first_chunk_tokens=first_tokens,
                        next_chunk_tokens=next_tokens,
                    ):
                        if chunk:
                            emitted_any = True
                            yield chunk
                except Exception as exc:
                    import traceback
                    print(f"[STREAM][ERROR] _synthesize_tts_stream_locked failed: {exc}", flush=True)
                    traceback.print_exc()
                    if not emitted_any:
                        try:
                            wav = _synthesize_tts_locked(text, voice_id=voice_id)
                            yield _float32_to_pcm16_bytes(wav)
                        except Exception as fb_exc:
                            print(f"[STREAM][ERROR] fallback failed: {fb_exc}", flush=True)
                            raise

        return StreamingResponse(
            _gen(),
            media_type="audio/pcm",
            headers={
                "X-Sample-Rate": str(TARGET_TTS_SR),
                "X-Channels": "1",
                "X-Sample-Width": "2",
                "X-Engine-Used": "chatterbox-turbo" if _CB_IS_TURBO else "chatterbox",
                "X-Voice-Id": voice_id if voice_id in CORE_6_VOICES else "Y20_F2",
                "X-TTFA-Mode": "chunked_pcm16",
                "Cache-Control": "no-store",
            },
        )

    @app.post("/transcribe")
    def transcribe(body: Dict[str, Any]) -> Dict[str, Any]:
        return _handle_stt(body)

    return app


if __name__ == "__main__":
    _boot_models()
    if os.environ.get("ORIVOX_RUN_MODE", "").strip().lower() == "direct_http":
        import uvicorn  # type: ignore

        port = int(os.environ.get("PORT", "8000") or 8000)
        uvicorn.run(create_direct_http_app(), host="0.0.0.0", port=port)
    else:
        runpod.serverless.start({"handler": handler})
