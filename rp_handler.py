"""
RunPod Serverless Handler — MiniMax H3 Reference-to-Video, character swap (ComfyUI)

Replaces the person in a reference video with the character from a reference
image (MiniMax H3 ref2va + character-swap LoRA + local VLM prompt enhancer).

API input schema:
  {
    "image":      str,    # Required*. Base64 character image (PNG/JPG).   *or image_url
    "image_url":  str,    #   Alternative to "image".
    "image2":     str,    # Optional. Second reference image (base64)  -> <Picture_2> in the prompt.
    "image2_url": str,    #   Alternative to "image2".
    "video":      str,    # Required*. Base64 reference video (mp4).       *or video_url
    "video_url":  str,    #   Alternative to "video" (recommended: /run request limit is 10 MB).
    "prompt":     str,    # Optional. Extra instructions appended to the built-in swap prompt.
    "aspect_ratio": str,  # Optional. Default "2:3 (Portrait Photo)". Short form also works: "9:16".
                          #   1:1, 2:3, 3:2, 3:4, 4:3, 9:16, 16:9, 21:9
    "megapixels": float,  # Optional. Default 0.7  (0.98 = official 768p).
    "duration":   float,  # Optional. Seconds, 4-15. Default 5.
    "lightning":  bool,   # Optional. Default true: 4 steps with turbo + character-swap LoRAs.
                          #   false: 20 steps, base model, no LoRAs.
    "skip_first_frames": int,  # Optional. Frames to skip at the start of the reference video. Default 0.
    "frame_load_cap":    int   # Optional. Max frames to load from the reference video. 0 = all. Default 0.
  }

API output schema:
  { "video": str, "seed": int }        # base64 MP4 (with audio)
  { "video_url": str, "seed": int }    # when S3 is configured (see below)

Large results: RunPod limits results to 10 MB (/run) and 20 MB (/runsync). If the
endpoint has BUCKET_ENDPOINT_URL, BUCKET_ACCESS_KEY_ID and BUCKET_SECRET_ACCESS_KEY set
(optionally BUCKET_NAME), the MP4 is uploaded and a presigned URL is returned instead.

Node map (api-workflow.json):
  "201" PrimitiveStringMultiline  user prompt
  "169" LoadImage                 character image (<Picture_1>)
  "203" LoadImage                 optional 2nd image (<Picture_2>), added only when image2 is sent
  "136" MiniMaxH3ReferenceToVideo ref_images.ref_image_0 / ref_image_1
  "149" VHS_LoadVideo             reference video
  "115" ResolutionSelector        aspect_ratio / megapixels
  "132" PrimitiveFloat            duration
  "146" PrimitiveBoolean          lightning on/off
  "182" H3VisionPromptor          prompt enhancer (duration, seed)
  "129" RandomNoise               sampler seed
  "92"  SaveVideo                 output
"""

import runpod
import os
import random
import websocket
import base64
import json
import uuid
import logging
import urllib.request
import urllib.parse
import urllib.error
import subprocess
import binascii
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SERVER_ADDRESS = os.getenv("SERVER_ADDRESS", "127.0.0.1")
CLIENT_ID = str(uuid.uuid4())

INPUT_DIR = "/comfyui/input"
OUTPUT_DIR = "/comfyui/output"
os.makedirs(INPUT_DIR, exist_ok=True)

WORKFLOW_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api-workflow.json")
with open(WORKFLOW_PATH) as f:
    WORKFLOW_TEMPLATE = json.load(f)

NODE_PROMPT    = "201"
NODE_IMAGE     = "169"
NODE_IMAGE2    = "203"   # created on the fly when image2 is provided
NODE_REF       = "136"   # MiniMaxH3ReferenceToVideo
NODE_VIDEO     = "149"
NODE_RES       = "115"
NODE_DURATION  = "132"
NODE_LIGHTNING = "146"
NODE_PROMPTOR  = "182"
NODE_NOISE     = "129"
NODE_SAVE      = "92"

# Exact option labels of ComfyUI's ResolutionSelector node
ASPECT_RATIOS = {
    "1:1":  "1:1 (Square)",
    "2:3":  "2:3 (Portrait Photo)",
    "3:2":  "3:2 (Photo)",
    "3:4":  "3:4 (Portrait Standard)",
    "4:3":  "4:3 (Standard)",
    "9:16": "9:16 (Portrait Widescreen)",
    "16:9": "16:9 (Widescreen)",
    "21:9": "21:9 (Ultrawide)",
}


# ──────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────

def save_b64(b64_data: str, path: str) -> None:
    try:
        decoded = base64.b64decode(b64_data)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"Base64 decode failed: {e}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(decoded)


def download_url_to_file(url: str, path: str) -> None:
    result = subprocess.run(
        ["wget", "-q", "--timeout=60", "--tries=3", "-O", path, url],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"Download failed for {url}: {result.stderr.strip()}")


def resolve_aspect_ratio(value) -> str:
    key = str(value).strip().split(" ")[0]
    if key not in ASPECT_RATIOS:
        raise ValueError(f"aspect_ratio must be one of {list(ASPECT_RATIOS)}; got {value!r}")
    return ASPECT_RATIOS[key]


def to_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def queue_prompt(prompt: dict) -> str:
    url = f"http://{SERVER_ADDRESS}:8188/prompt"
    payload = json.dumps({"prompt": prompt, "client_id": CLIENT_ID}).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req)
        return json.loads(resp.read())["prompt_id"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        logger.error(f"ComfyUI /prompt rejected: {body}")
        raise RuntimeError(f"ComfyUI 400: {body}")


def get_file_bytes(filename: str, subfolder: str, folder_type: str) -> bytes:
    params = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": folder_type})
    with urllib.request.urlopen(f"http://{SERVER_ADDRESS}:8188/view?{params}") as r:
        return r.read()


def get_history(prompt_id: str) -> dict:
    with urllib.request.urlopen(f"http://{SERVER_ADDRESS}:8188/history/{prompt_id}") as r:
        return json.loads(r.read())


def run_workflow(ws: websocket.WebSocket, prompt: dict) -> tuple:
    """Queue prompt, wait for completion, return (video_bytes, filename) from the SaveVideo node."""
    prompt_id = queue_prompt(prompt)
    logger.info(f"Queued prompt_id={prompt_id}")

    while True:
        raw = ws.recv()
        if not isinstance(raw, str):
            continue   # binary frame — skip
        msg = json.loads(raw)
        if msg["type"] == "executing":
            data = msg["data"]
            if data["node"] is None and data["prompt_id"] == prompt_id:
                logger.info("ComfyUI execution complete")
                break
        elif msg["type"] == "execution_error":
            d = msg["data"]
            raise RuntimeError(
                f"ComfyUI execution error in node {d.get('node_id')} ({d.get('node_type')}): "
                f"{d.get('exception_type')}: {d.get('exception_message')}"
            )

    outputs = get_history(prompt_id).get(prompt_id, {}).get("outputs", {})
    files = outputs.get(NODE_SAVE, {}).get("images", [])
    if not files:
        raise RuntimeError("SaveVideo produced no output file")
    info = files[0]
    data = get_file_bytes(info["filename"], info.get("subfolder", ""), info.get("type", "output"))

    # free disk on long-lived workers
    try:
        os.remove(os.path.join(OUTPUT_DIR, info.get("subfolder", ""), info["filename"]))
    except OSError:
        pass
    return data, info["filename"]


def s3_configured(job: dict) -> bool:
    if job.get("s3Config"):
        return True
    return all(os.environ.get(k) for k in ("BUCKET_ENDPOINT_URL", "BUCKET_ACCESS_KEY_ID", "BUCKET_SECRET_ACCESS_KEY"))


def upload_video(job: dict, task_id: str, data: bytes, filename: str) -> str:
    from runpod.serverless.utils import rp_upload   # lazy: needs boto3
    creds = job.get("s3Config")
    bucket_creds, bucket_name = None, os.environ.get("BUCKET_NAME")
    if creds:
        bucket_creds = {
            "endpointUrl":  creds["endpointUrl"],
            "accessId":     creds["accessId"],
            "accessSecret": creds["accessSecret"],
        }
        bucket_name = creds.get("bucketName") or bucket_name
    return rp_upload.upload_in_memory_object(
        file_name=filename,
        file_data=data,
        bucket_creds=bucket_creds,
        bucket_name=bucket_name,
        prefix=job.get("id") or task_id,
    )


# ──────────────────────────────────────────────
# RunPod handler
# ──────────────────────────────────────────────

def handler(job: dict) -> dict:
    job_input = job.get("input", {})
    task_id = f"task_{uuid.uuid4().hex[:8]}"
    logger.info(f"[{task_id}] input keys: {list(job_input.keys())}")

    img_path = f"{INPUT_DIR}/{task_id}_img1.png"
    vid_name = f"{task_id}_ref.mp4"          # VHS_LoadVideo takes a file name inside the input dir
    vid_path = f"{INPUT_DIR}/{vid_name}"
    img2_path = f"{INPUT_DIR}/{task_id}_img2.png"
    created = [img_path, img2_path, vid_path]
    has_image2 = False

    try:
        # ── Character image (required) ──
        try:
            if "image" in job_input:
                save_b64(job_input["image"], img_path)
            elif "image_url" in job_input:
                download_url_to_file(job_input["image_url"], img_path)
            else:
                return {"error": "Provide 'image' (base64) or 'image_url'."}

            # ── Reference video (required) ──
            if "video" in job_input:
                save_b64(job_input["video"], vid_path)
            elif "video_url" in job_input:
                download_url_to_file(job_input["video_url"], vid_path)
            else:
                return {"error": "Provide 'video' (base64) or 'video_url'."}

            # ── Optional second image ──
            if job_input.get("image2"):
                save_b64(job_input["image2"], img2_path)
                has_image2 = True
            elif job_input.get("image2_url"):
                download_url_to_file(job_input["image2_url"], img2_path)
                has_image2 = True
        except (ValueError, RuntimeError) as e:
            return {"error": str(e)}

        # ── Parameters ──
        try:
            aspect_ratio = resolve_aspect_ratio(job_input.get("aspect_ratio", "2:3"))
            megapixels   = float(job_input.get("megapixels", 0.7))
            duration     = float(job_input.get("duration", 5))
            lightning    = to_bool(job_input.get("lightning", True))
            skip_frames  = int(job_input.get("skip_first_frames", 0))
            frame_cap    = int(job_input.get("frame_load_cap", 0))
        except (ValueError, TypeError) as e:
            return {"error": f"Invalid parameter: {e}"}

        if not 0.1 <= megapixels <= 16:
            return {"error": "'megapixels' must be between 0.1 and 16."}
        if not 4 <= duration <= 15:
            return {"error": "'duration' must be between 4 and 15 seconds."}
        if skip_frames < 0 or frame_cap < 0:
            return {"error": "'skip_first_frames' and 'frame_load_cap' must be >= 0."}

        extra_prompt = str(job_input.get("prompt", "") or "").strip()
        seed = random.randint(0, 2**32 - 1)

        logger.info(
            f"[{task_id}] aspect={aspect_ratio}, mp={megapixels}, duration={duration}s, "
            f"image2={has_image2}, lightning={lightning}, skip={skip_frames}, cap={frame_cap}, seed={seed}, prompt={extra_prompt!r}"
        )

        # ── Patch workflow ──
        wf = json.loads(json.dumps(WORKFLOW_TEMPLATE))   # deep copy
        wf[NODE_PROMPT]["inputs"]["value"]            = extra_prompt
        wf[NODE_IMAGE]["inputs"]["image"]             = img_path
        if has_image2:
            wf[NODE_IMAGE2] = {"class_type": "LoadImage", "inputs": {"image": img2_path}}
            wf[NODE_REF]["inputs"]["ref_images.ref_image_1"] = [NODE_IMAGE2, 0]
        wf[NODE_VIDEO]["inputs"]["video"]             = vid_name
        wf[NODE_VIDEO]["inputs"]["skip_first_frames"] = skip_frames
        wf[NODE_VIDEO]["inputs"]["frame_load_cap"]    = frame_cap
        wf[NODE_RES]["inputs"]["aspect_ratio"]        = aspect_ratio
        wf[NODE_RES]["inputs"]["megapixels"]          = megapixels
        wf[NODE_DURATION]["inputs"]["value"]          = duration
        wf[NODE_LIGHTNING]["inputs"]["value"]         = lightning
        wf[NODE_PROMPTOR]["inputs"]["duration"]       = duration
        wf[NODE_PROMPTOR]["inputs"]["seed"]           = seed
        wf[NODE_NOISE]["inputs"]["noise_seed"]        = seed

        # ── Connect WebSocket (retry up to 5 min — ComfyUI may still be starting) ──
        ws_url = f"ws://{SERVER_ADDRESS}:8188/ws?clientId={CLIENT_ID}"
        ws = websocket.WebSocket()
        for attempt in range(60):
            try:
                ws.connect(ws_url)
                logger.info(f"WebSocket connected (attempt {attempt + 1})")
                break
            except Exception as e:
                logger.warning(f"WS connect attempt {attempt + 1}/60 failed: {e}")
                if attempt == 59:
                    return {"error": "WebSocket connection timeout — ComfyUI may still be loading"}
                time.sleep(5)

        # ── Run ──
        try:
            video_bytes, filename = run_workflow(ws, wf)
        except RuntimeError as e:
            return {"error": str(e)}
        finally:
            ws.close()

        size_mb = len(video_bytes) / 1_048_576
        logger.info(f"[{task_id}] Done — {filename} ({size_mb:.1f} MB)")

        # ── Return: S3 URL if configured, otherwise base64 ──
        if s3_configured(job):
            try:
                url = upload_video(job, task_id, video_bytes, filename)
                if url.startswith("http"):
                    return {"video_url": url, "seed": seed}
                logger.warning(f"[{task_id}] S3 upload returned a non-URL ({url}); falling back to base64")
            except Exception as e:
                logger.warning(f"[{task_id}] S3 upload failed ({e}); falling back to base64")

        if size_mb * 4 / 3 > 9.5:
            logger.warning(
                f"[{task_id}] base64 result is ~{size_mb * 4 / 3:.1f} MB: over RunPod's 10 MB /run limit "
                f"(20 MB for /runsync). Configure S3 (BUCKET_* env vars) to return a URL instead."
            )
        return {"video": base64.b64encode(video_bytes).decode("utf-8"), "seed": seed}

    finally:
        for p in created:
            try:
                os.remove(p)
            except OSError:
                pass


runpod.serverless.start({"handler": handler})
