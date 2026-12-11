#!/bin/bash
set -e

# ── Hot-patch: pull latest handler & workflow from GitHub on every boot ──────
# rp_handler.py and api-workflow.json changes never need a rebuild.
# HANDLER_REF lets a test endpoint pull from a branch (default: main).
HANDLER_REF="${HANDLER_REF:-main}"
GITHUB_RAW="https://raw.githubusercontent.com/aigeek1980/minimax-h3-video-serverless/${HANDLER_REF}"
echo "Handler source: ${HANDLER_REF}"

echo "Fetching latest handler from GitHub..."
curl -sf -o /rp_handler.py "${GITHUB_RAW}/rp_handler.py" \
    && echo "✅ rp_handler.py updated" \
    || echo "⚠️  Failed to fetch rp_handler.py — using baked-in version"

curl -sf -o /api-workflow.json "${GITHUB_RAW}/api-workflow.json" \
    && echo "✅ api-workflow.json updated" \
    || echo "⚠️  Failed to fetch api-workflow.json — using baked-in version"

# ── Locate models on the network volume ──────────────────────────────────────
# The volume is mounted at /runpod-volume in serverless. Your pod used
# /workspace/ComfyUI/ComfyUI/models, so the same tree normally sits at
# /runpod-volume/ComfyUI/ComfyUI/models. We detect it by looking for the main model.
# Override with the env var MODELS_BASE_PATH (the folder that contains diffusion_models/).
MARKER="diffusion_models/minimax-h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors"

detect_models_base() {
    if [ -n "${MODELS_BASE_PATH}" ]; then echo "${MODELS_BASE_PATH}"; return; fi
    for c in \
        /runpod-volume/ComfyUI/ComfyUI/models \
        /runpod-volume/ComfyUI/models \
        /runpod-volume/models \
        /runpod-volume/workspace/ComfyUI/ComfyUI/models \
        /runpod-volume/workspace/ComfyUI/models; do
        if [ -f "$c/$MARKER" ]; then echo "$c"; return; fi
    done
    # fallback: search the volume (cold start only)
    f=$(find /runpod-volume -maxdepth 8 -type f -path "*/$MARKER" 2>/dev/null | head -n 1)
    if [ -n "$f" ]; then dirname "$(dirname "$(dirname "$f")")"; return; fi
}

echo "Looking for models on the network volume..."
if [ ! -d /runpod-volume ]; then
    echo "Error: /runpod-volume does not exist — attach the network volume to this endpoint."
    exit 1
fi
MODELS_BASE="$(detect_models_base)"
if [ -z "$MODELS_BASE" ]; then
    echo "Error: could not find $MARKER on /runpod-volume."
    echo "Top-level contents of /runpod-volume:"; ls -la /runpod-volume | head -n 30
    echo "Set MODELS_BASE_PATH to the folder that contains diffusion_models/."
    exit 1
fi
echo "✅ Models folder: $MODELS_BASE"

missing=0
for rel in \
    diffusion_models/minimax-h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
    text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
    text_encoders/qwen3vl_4b_bf16.safetensors \
    vae/minimax-h3/minimax_h3_video_vae_fp16.safetensors \
    vae/minimax-h3/minimax_h3_audio_vae_fp32.safetensors \
    loras/minimax-h3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors \
    loras/minimax-h3/h3_character_swap_v1.5.safetensors; do
    if [ -f "$MODELS_BASE/$rel" ]; then echo "  ✅ $rel"; else echo "  ❌ MISSING: $rel"; missing=1; fi
done
if [ $missing -ne 0 ]; then
    echo "Error: required model files are missing on the network volume."
    exit 1
fi

cat > /tmp/extra_model_paths_volume.yaml << EOF
runpod_volume:
  base_path: ${MODELS_BASE}
  diffusion_models: diffusion_models/
  unet: diffusion_models/
  text_encoders: text_encoders/
  clip: text_encoders/
  vae: vae/
  loras: loras/
EOF

# ── CUDA check ───────────────────────────────────────────────────────────────
echo "Checking CUDA..."
if ! python3 -c "import torch; assert torch.cuda.is_available(), 'No CUDA'"; then
    echo "Error: CUDA not available. Exiting."
    exit 1
fi
echo "✅ CUDA available"

# ── Start ComfyUI in background ──────────────────────────────────────────────
echo "Starting ComfyUI..."
python /comfyui/main.py --listen 127.0.0.1 --port 8188 \
    --extra-model-paths-config /tmp/extra_model_paths_volume.yaml \
    > /var/log/comfyui.log 2>&1 &

# ── Wait for ComfyUI to be ready ─────────────────────────────────────────────
echo "Waiting for ComfyUI to be ready..."
max_wait=300
waited=0
while [ $waited -lt $max_wait ]; do
    if curl -s http://127.0.0.1:8188/ > /dev/null 2>&1; then
        echo "✅ ComfyUI is ready! (${waited}s)"
        break
    fi
    sleep 2
    waited=$((waited + 2))
done

if [ $waited -ge $max_wait ]; then
    echo "Error: ComfyUI failed to start within ${max_wait}s — last log lines:"
    tail -n 40 /var/log/comfyui.log
    exit 1
fi

# ── Start RunPod handler ──────────────────────────────────────────────────────
echo "Starting handler..."
exec python -u /rp_handler.py
