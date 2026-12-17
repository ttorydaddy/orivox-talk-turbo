# ORIVOX Talk Serverless Container (Chatterbox-Turbo 350M MIT + faster-whisper large-v3-turbo)
# Strictly open-source packages + rp_handler.py ONLY.
# Zero proprietary weights, zero API keys baked into image.

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TRANSFORMERS_NO_TORCHVISION=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_ENABLE_HF_TRANSFER=1

# System audio utilities (ffmpeg + libsndfile1)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Ensure torchaudio matches torch 2.4.1+cu124 and remove torchvision to prevent transformers conflict
RUN python3 -m pip uninstall -y torchvision >/dev/null 2>&1 || true \
    && python3 -c "import torchaudio" 2>/dev/null || \
       python3 -m pip install --no-cache-dir "torchaudio==2.4.1" --index-url https://download.pytorch.org/whl/cu124

# Lock torch/torchaudio and zero-conflict versions verified on CUDA 12.4
RUN python3 - <<'PYEOF'
import importlib.metadata, re
from pathlib import Path
lines = []
for pkg in ("torch", "torchaudio"):
    try:
        ver = importlib.metadata.version(pkg)
        m = re.match(r"^(\d+)\.(\d+)", ver)
        if m:
            maj, minor = int(m.group(1)), int(m.group(2))
            lines.append(f"{pkg}>={maj}.{minor},<{maj}.{minor + 1}")
    except importlib.metadata.PackageNotFoundError:
        pass
lines.extend([
    "numpy==1.26.4",
    "scipy==1.14.1",
    "huggingface-hub==0.26.2",
    "transformers==4.46.3",
])
Path("/tmp/constraints.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("[DOCKER] Constraints:", lines, flush=True)
PYEOF

# Install Chatterbox-Turbo (--no-deps to exclude gradio/spacy-pkuseg) + faster-whisper + runpod
RUN python3 -m pip install --no-cache-dir --no-deps \
        "chatterbox-tts==0.1.7" \
        "s3tokenizer==0.2.0" \
    && python3 -m pip install --no-cache-dir -c /tmp/constraints.txt \
        runpod \
        faster-whisper \
        boto3 \
        soundfile \
        hf-transfer \
        "numpy==1.26.4" \
        "scipy==1.14.1" \
        "librosa==0.11.0" \
        "huggingface-hub==0.26.2" \
        "transformers==4.46.3" \
        "diffusers==0.29.0" \
        "accelerate==1.1.1" \
        "safetensors==0.5.3" \
        "omegaconf==2.3.0" \
        "einops==0.8.0" \
        "conformer==0.3.2" \
        "resemble-perth==1.0.1" \
        "onnx==1.17.0" \
        "pyloudnorm" \
        "pykakasi==2.3.0" \
        "pyyaml" \
        "tqdm" \
        "fastapi" \
        "uvicorn[standard]"

# Verify all imports & auto-heal any missing pure-python dep at build time
RUN python3 - <<'PYEOF'
import importlib, subprocess, sys
FORBIDDEN = {"gradio", "spacy_pkuseg", "spacy-pkuseg", "torchvision"}
MOD_TO_PKG = {
    "yaml": "pyyaml",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "perth": "resemble-perth",
    "huggingface_hub": "huggingface-hub",
    "pkg_resources": "setuptools",
}
def check():
    import torch, torchaudio, runpod, faster_whisper, boto3, soundfile, av
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    from chatterbox.tts import ChatterboxTTS
    print("[DOCKER] ALL IMPORTS OK:", torch.__version__, flush=True)

for attempt in range(5):
    try:
        check()
        break
    except ModuleNotFoundError as exc:
        mod = (exc.name or "").split(".")[0]
        if not mod or mod in FORBIDDEN:
            raise
        pkg = MOD_TO_PKG.get(mod, mod.replace("_", "-"))
        print(f"[DOCKER] Auto-installing '{mod}' -> '{pkg}'...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", "/tmp/constraints.txt", pkg])
        importlib.invalidate_caches()
else:
    check()
PYEOF
RUN rm -f /tmp/constraints.txt \
    && python3 -c "import pathlib, site; dirs = [str(pathlib.Path(sp)/rel) for sp in site.getsitepackages() for rel in ('nvidia/cudnn/lib','nvidia/cublas/lib','torch/lib') if (pathlib.Path(sp)/rel).is_dir()]; dirs.append('/opt/conda/lib'); pathlib.Path('/etc/ld.so.conf.d/orivox_cuda.conf').write_text('\n'.join(dirs) + '\n')" \
    && ldconfig

# Pre-download open-source model weights into /app/hf_cache to minimize Cold Start
RUN mkdir -p /app/hf_cache && python3 - <<'PYEOF'
from huggingface_hub import snapshot_download
from faster_whisper.utils import download_model

print("[DOCKER] Pre-downloading ResembleAI/chatterbox-turbo...", flush=True)
p1 = snapshot_download("ResembleAI/chatterbox-turbo")
print("[DOCKER] Downloaded chatterbox-turbo ->", p1, flush=True)

print("[DOCKER] Pre-downloading faster-whisper large-v3-turbo...", flush=True)
p2 = download_model("large-v3-turbo")
print("[DOCKER] Downloaded faster-whisper large-v3-turbo ->", p2, flush=True)
PYEOF

WORKDIR /app
COPY rp_handler.py /app/rp_handler.py

CMD ["python3", "-u", "/app/rp_handler.py"]
