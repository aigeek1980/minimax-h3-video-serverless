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
  {
    "video":         str | null,   # base64 MP4 (with audio); null when too large to inline
    "seed":          int,
    "final_prompt":  str,          # the exact prompt the model received (for debugging)
    "filename":      str,          # swap_<job_id>.mp4
    "format":        "mp4",
    "size_bytes":    int,
    "drive_file_id": str,          # only when Google Drive is configured and the upload worked
    "drive_link":    str,
    "drive_error":   str,          # only when the Drive upload failed (job still succeeds)
    "video_omitted": str,          # only when "video" is null
    "video_url":     str           # only when S3 is configured (then "video" is not returned)
  }
  {"error": str}                   # bad input, ComfyUI failure, or no way to deliver the result

Delivery order: Google Drive first, then S3 (video_url), otherwise inline base64.
Inline base64 is only used when it fits MAX_INLINE_MB (RunPod limits results to 10 MB on /run
and 20 MB on /runsync). If the video is too large to inline and there is no drive_link /
video_url, the job returns an error instead of a "success" with no usable output.

Endpoint environment variables (all optional):
  GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REFRESH_TOKEN   all three enable Drive upload
  GOOGLE_DRIVE_FOLDER_ID    target folder (My Drive root when unset)
  GDRIVE_MAKE_PUBLIC        "true" = anyone-with-link can view. Leave unset for private output.
  MAX_INLINE_MB             inline base64 limit, default 9
  BUCKET_ENDPOINT_URL, BUCKET_ACCESS_KEY_ID, BUCKET_SECRET_ACCESS_KEY, BUCKET_NAME   S3 upload

Node map (api-workflow.json):
  "201" PrimitiveStringMultiline  user prompt
  "169" LoadImage                 character image (<Picture_1>)
  "203" LoadImage                 optional 2nd image (<Picture_2>), added only when image2 is sent
  "136" MiniMaxH3ReferenceToVideo ref_images.ref_image_0 / ref_image_1
  "149" VHS_LoadVideo             reference video
  "115" ResolutionSelector        aspect_ratio / megapixels
  "132" PrimitiveFloat            duration
  "146" PrimitiveBoolean          lightning on/off
  "182" H3VisionAnalyzer          describes the character image (text appended to the prompt)
  "300" PreviewAny                exposes the assembled prompt -> final_prompt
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
import re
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
NODE_VISION    = "182"
NODE_PROMPT_PREVIEW = "300"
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

VIDEO_EXTS = ('.mp4', '.webm', '.mkv', '.mov', '.avi', '.gif')

# ---------------------------------------------------------------------------
# Google Drive upload (same implementation as the I2V worker).
# Drive REST API over urllib — no extra pip packages. Configured by env vars;
# if absent, upload is skipped. A Drive failure never fails the job.
# ---------------------------------------------------------------------------

_gd_token = {"value": None, "expires_at": 0.0}


def gdrive_configured():
    return all(os.getenv(k) for k in
               ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REFRESH_TOKEN"))


def gdrive_access_token():
    """Exchange the refresh token for an access token, cached until it expires."""
    now = time.time()
    if _gd_token["value"] and now < _gd_token["expires_at"] - 60:
        return _gd_token["value"]

    body = urllib.parse.urlencode({
        "client_id": os.environ["GOOGLE_CLIENT_ID"],
        "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
        "refresh_token": os.environ["GOOGLE_REFRESH_TOKEN"],
        "grant_type": "refresh_token",
    }).encode()

    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token", data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            tok = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise Exception(f"Drive token refresh failed ({e.code}): {e.read().decode()[:400]}")

    _gd_token["value"] = tok["access_token"]
    _gd_token["expires_at"] = now + int(tok.get("expires_in", 3600))
    return _gd_token["value"]


def gdrive_upload(data, filename, mime="video/mp4"):
    """Resumable upload. Google recommends resumable above ~5MB, which video
    comfortably exceeds. Returns the created file resource."""
    token = gdrive_access_token()

    meta = {"name": filename}
    folder = os.getenv("GOOGLE_DRIVE_FOLDER_ID")
    if folder:
        meta["parents"] = [folder]

    init = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files"
        "?uploadType=resumable&supportsAllDrives=true"
        "&fields=id,name,size,webViewLink",
        data=json.dumps(meta).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": mime,
            "X-Upload-Content-Length": str(len(data)),
        },
        method="POST")
    try:
        with urllib.request.urlopen(init, timeout=60) as r:
            session_url = r.headers["Location"]
    except urllib.error.HTTPError as e:
        raise Exception(f"Drive session init failed ({e.code}): {e.read().decode()[:400]}")
    if not session_url:
        raise Exception("Drive session init returned no Location header")

    put = urllib.request.Request(
        session_url, data=data,
        headers={"Content-Type": mime, "Content-Length": str(len(data))},
        method="PUT")
    try:
        with urllib.request.urlopen(put, timeout=900) as r:
            info = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise Exception(f"Drive upload failed ({e.code}): {e.read().decode()[:400]}")

    if os.getenv("GDRIVE_MAKE_PUBLIC", "").lower() == "true":
        try:
            perm = urllib.request.Request(
                f"https://www.googleapis.com/drive/v3/files/{info['id']}/permissions"
                "?supportsAllDrives=true",
                data=json.dumps({"role": "reader", "type": "anyone"}).encode(),
                headers={"Authorization": f"Bearer {token}",
                         "Content-Type": "application/json"},
                method="POST")
            urllib.request.urlopen(perm, timeout=30).close()
            info["public"] = True
        except Exception as e:
            logger.warning(f"Drive uploaded but making it public failed: {e}")
            info["public"] = False

    return info


def collect_outputs(history_outputs):
    """Pull every saved file out of ComfyUI's history, whatever key it used.

    Save nodes report results under different keys ('videos', 'images', 'gifs', ...) and
    the key has changed across ComfyUI versions, so walk every key and treat any list of
    dicts carrying a 'filename' as saved files.
    """
    found = []
    for node_id, node_output in history_outputs.items():
        if not isinstance(node_output, dict):
            continue
        for key, value in node_output.items():
            if not isinstance(value, list):
                continue
            for entry in value:
                if isinstance(entry, dict) and 'filename' in entry:
                    found.append({
                        'node_id': node_id,
                        'key': key,
                        'filename': entry['filename'],
                        'subfolder': entry.get('subfolder', ''),
                        'type': entry.get('type', 'output'),
                    })
    return found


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
    """Queue prompt, wait for completion, return (video_bytes, filename, final_prompt)."""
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
    for nid, out in outputs.items():       # log the shape so surprises are diagnosable from logs
        if isinstance(out, dict):
            logger.info(f"  output node {nid}: keys={list(out.keys())}")

    files = collect_outputs({NODE_SAVE: outputs.get(NODE_SAVE, {})}) or collect_outputs(outputs)
    if not files:
        logger.error(f"No saved files in history. Raw outputs: {json.dumps(outputs)[:2000]}")
        raise RuntimeError("SaveVideo produced no output file")
    videos = [f for f in files if f["filename"].lower().endswith(VIDEO_EXTS)]
    info = (videos or files)[0]
    data = get_file_bytes(info["filename"], info["subfolder"], info["type"])

    # free disk on long-lived workers
    try:
        os.remove(os.path.join(OUTPUT_DIR, info["subfolder"], info["filename"]))
    except OSError:
        pass
    texts = outputs.get(NODE_PROMPT_PREVIEW, {}).get("text") or [None]
    return data, info["filename"], texts[0]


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
        wf[NODE_PROMPT]["inputs"]["value"]            = f"\n\n{extra_prompt}" if extra_prompt else ""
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
        wf[NODE_VISION]["inputs"]["seed"]             = seed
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
            video_bytes, filename, final_prompt = run_workflow(ws, wf)
        except RuntimeError as e:
            return {"error": str(e)}
        finally:
            ws.close()

        size_mb = len(video_bytes) / 1_048_576
        logger.info(f"[{task_id}] Done — {filename} ({size_mb:.1f} MB)")

        # ComfyUI restarts its file counter every job (we delete outputs), so its filename is
        # always ..._00001_. Name the delivered file after the job instead.
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "mp4"
        job_ref = re.sub(r"[^A-Za-z0-9._-]", "_", str(job.get("id") or task_id))
        out_name = f"swap_{job_ref}.{ext}"
        result = {"seed": seed, "filename": out_name, "format": ext, "size_bytes": len(video_bytes),
                  "final_prompt": final_prompt}
        logger.info(f"[{task_id}] final prompt:\n{final_prompt}")

        # 1) Google Drive first, so the file is stored even if the response can't carry it.
        if gdrive_configured():
            try:
                info = gdrive_upload(video_bytes, out_name, mime=f"video/{ext}")
                result["drive_file_id"] = info.get("id")
                result["drive_link"] = info.get("webViewLink")
                logger.info(f"[{task_id}] Uploaded to Google Drive: {info.get('id')} {info.get('webViewLink', '')}")
            except Exception as e:
                logger.error(f"[{task_id}] Google Drive upload failed: {e}")
                result["drive_error"] = str(e)
        else:
            logger.info(f"[{task_id}] Google Drive not configured — skipping upload")

        # 2) S3 (unchanged behaviour): returns video_url instead of the inline video.
        if s3_configured(job):
            try:
                url = upload_video(job, task_id, video_bytes, out_name)
                if url.startswith("http"):
                    result["video_url"] = url
                    return result
                logger.warning(f"[{task_id}] S3 upload returned a non-URL ({url}); continuing")
            except Exception as e:
                logger.warning(f"[{task_id}] S3 upload failed ({e}); continuing")

        # 3) Inline base64, capped (RunPod: 10 MB on /run, 20 MB on /runsync; base64 adds ~33%).
        max_mb = os.getenv("MAX_INLINE_MB", "9")
        if len(video_bytes) * 4 / 3 <= float(max_mb) * 1_000_000:
            result["video"] = base64.b64encode(video_bytes).decode("utf-8")
            return result

        omitted = (f"{len(video_bytes) / 1e6:.1f} MB exceeds the inline limit (MAX_INLINE_MB={max_mb}). "
                   f"Use drive_link to retrieve it.")
        if result.get("drive_link"):
            result["video"] = None
            result["video_omitted"] = omitted
            logger.warning(f"[{task_id}] {omitted}")
            return result

        # Too big to return and nowhere else to find it: fail loudly instead of "succeeding" empty.
        msg = (f"Video generated ({len(video_bytes) / 1e6:.1f} MB) but cannot be delivered: it exceeds the "
               f"inline limit (MAX_INLINE_MB={max_mb}) and there is no Drive link or S3 URL.")
        if result.get("drive_error"):
            msg += f" Drive upload failed: {result['drive_error']}"
        else:
            msg += " Configure Google Drive or S3 on the endpoint."
        logger.error(f"[{task_id}] {msg}")
        return {"error": msg}

    finally:
        for p in created:
            try:
                os.remove(p)
            except OSError:
                pass


runpod.serverless.start({"handler": handler})
