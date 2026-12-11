FROM runpod/worker-comfyui:5.8.4-base

# curl: start.sh hot-patch | git: custom nodes | ffmpeg: VideoHelperSuite | wget: handler URL downloads
RUN apt-get update && apt-get install -y --no-install-recommends curl git ffmpeg wget \
    && rm -rf /var/lib/apt/lists/*
# boto3: optional S3 upload of the result (videos can exceed RunPod's 10 MB result limit)
RUN pip install --no-cache-dir websocket-client boto3

# Replace ComfyUI with the latest version — the 5.8.4-base build is too old for the
# MiniMax H3 nodes (MiniMaxH3ReferenceToVideo, ComfySwitchNode, ResolutionSelector, ...).
RUN rm -rf /comfyui \
    && git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /comfyui

# Install ComfyUI's requirements WITHOUT touching the torch stack that ships in the base image
# (constraints file). No --quiet and no progress bars, so the build log shows what pip is doing.
# If ComfyUI ever needs a newer torch, this fails fast with a clear resolver error instead of
# silently downloading several GB.
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch-pins.txt || true; \
    echo "--- torch pins:"; cat /tmp/torch-pins.txt; \
    pip install --progress-bar off -r /comfyui/requirements.txt -c /tmp/torch-pins.txt

# ── Custom nodes (pinned to the commits used in the workflow) ────────────────
# If a pin is not found the build continues with the default branch (warning is printed).
RUN git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git /comfyui/custom_nodes/ComfyUI-VideoHelperSuite \
    && cd /comfyui/custom_nodes/ComfyUI-VideoHelperSuite \
    && (git checkout 4ee72c065db22c9d96c2427954dc69e7b908444b || echo "WARNING: VHS pin not found, using HEAD") \
    && pip install -r requirements.txt --quiet

RUN git clone https://github.com/benjiyaya/ComfyUI-H3-VisionPromptor.git /comfyui/custom_nodes/ComfyUI-H3-VisionPromptor \
    && cd /comfyui/custom_nodes/ComfyUI-H3-VisionPromptor \
    && (git checkout 24a3671baf08a13dac92d48b91641f472b8ac6a4 || echo "WARNING: VisionPromptor pin not found, using HEAD")

# Build-time smoke test: start ComfyUI on CPU so a startup-breaking dependency fails the
# BUILD instead of a live worker.
RUN cd /comfyui && timeout 600 python main.py --quick-test-for-ci --cpu

# ── Models ───────────────────────────────────────────────────────────────────
# NOT baked in: they are read from the RunPod network volume (mounted at /runpod-volume).
# start.sh finds the models folder on the volume and builds extra_model_paths for ComfyUI.

# ── Handler & workflow ───────────────────────────────────────────────────────
# start.sh hot-patches these from GitHub on every boot (no rebuild for handler changes).
COPY rp_handler.py     /rp_handler.py
COPY api-workflow.json /api-workflow.json
COPY start.sh          /start.sh
RUN chmod +x /start.sh

CMD ["/start.sh"]
