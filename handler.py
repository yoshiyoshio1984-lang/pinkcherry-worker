"""
RunPod serverless worker: PinkCherry LTX-2.3 (SexGod1979 NSFW fine-tune)
via ComfyUI. TEST worker for comparison against the 10Eros worker.

Same JSON contract as the app's LTX worker:
  Input (job["input"]):
    prompt          str, required
    image_base64    str, optional - start frame; I2V when given, T2V when absent
    negative_prompt str, optional
    width           int, optional - default 768 (rounded to a multiple of 32)
    height          int, optional - default 512 (rounded to a multiple of 32)
    num_frames      int, optional - default 121 (rounded to 8k+1)
    frame_rate      float, optional - default 24
    seed            int, optional - default random
    (num_inference_steps / guidance_scale are accepted but ignored: the
     PinkCherry recipe fixes the sampler schedule and cfg.)
  Output:
    {"video_base64": str, "width": int, "height": int, "fps": 24,
     "num_frames": int, "seed": int, "model": "SexGod1979/PinkCherry-LTX2.3-v1.8",
     "has_audio": true, "mode": "ltx-i2v" | "ltx-t2v"}

Recipe (author's v1.8 workflow, core ComfyUI nodes only, two stages):
  - PinkCherry v1.8 FP8 scaled checkpoint + Heretic Gemma 3 12B FP8 encoder
  - Official LTX-2.3 distilled LoRA (dynamic-rank bf16) at strength 0.6
  - Stage 1 at half resolution: euler_ancestral_cfg_pp, cfg 1.0,
    author sigma curve (19 steps)
  - Latent upscale x2, stage 2: euler_cfg_pp, cfg 1.0,
    sigmas "0.85, 0.7250, 0.4219, 0.0"
  - Audio generated together with the video.
Recommended GPU: 48GB band.
"""

import base64
import glob
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import runpod

COMFYUI_DIR = "/comfyui"
COMFYUI_URL = "http://127.0.0.1:8188"
INPUT_DIR = os.path.join(COMFYUI_DIR, "input")
OUTPUT_DIR = os.path.join(COMFYUI_DIR, "output")

CKPT_NAME = "PinkCherry_FineTune_fp8scaled_v1_8_LTX23.safetensors"
GEMMA_NAME = "gemma-3-12b-it-heretic-v2_fp8_e4m3fn.safetensors"
LORA_NAME = "ltx-2.3-22b-distilled-1.1_lora-dynamic_fro09_avg_rank_111_bf16.safetensors"
LORA_STRENGTH = 0.6
UPSCALER_NAME = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
MODEL_LABEL = "SexGod1979/PinkCherry-LTX2.3-v1.8"

STAGE1_SIGMAS = (
    "1.0, 0.998, 0.995, 0.99, 0.982, 0.97, 0.94, 0.89, 0.82, 0.73, "
    "0.62, 0.50, 0.38, 0.27, 0.18, 0.11, 0.06, 0.03, 0.01, 0.0"
)
STAGE2_SIGMAS = "0.85, 0.7250, 0.4219, 0.0"
GUIDER_CFG = 1.0

DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 512
DEFAULT_FRAMES = 121
DEFAULT_FPS = 24.0
DEFAULT_NEGATIVE = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, "
    "subtitles, captions, text, watermark, still image, bad anatomy"
)
JOB_TIMEOUT_SEC = 1200


def log(*args):
    print(*args, flush=True)


# ------------------------------------------------------------------- init

def download_models():
    log("Downloading models (if needed) ...")
    subprocess.run(["/bin/bash", "/download_models.sh"], check=True)
    log("Models ready.")


def start_comfyui():
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
         "--disable-auto-launch"],
        cwd=COMFYUI_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _pump():
        for line in proc.stdout:
            print("[comfyui]", line.rstrip(), flush=True)

    threading.Thread(target=_pump, daemon=True).start()

    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(COMFYUI_URL + "/system_stats", timeout=5) as r:
                if r.status == 200:
                    log("ComfyUI is ready.")
                    return proc
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("ComfyUI did not become ready within 600s")


# ------------------------------------------------------------------- helpers

def save_input_image(b64, name):
    raw = base64.b64decode(b64)
    path = os.path.join(INPUT_DIR, name)
    with open(path, "wb") as f:
        f.write(raw)
    return name


def build_workflow(prompt_text, negative_text, image_name,
                   width, height, num_frames, fps, seed):
    # Stage 1 runs at half resolution (multiples of 32), then the latent
    # is upscaled x2 for the stage-2 refinement pass.
    half_w = max(32, (width // 2 // 32) * 32)
    half_h = max(32, (height // 2 // 32) * 32)

    wf = {}
    wf["1"] = {"class_type": "CheckpointLoaderSimple",
               "inputs": {"ckpt_name": CKPT_NAME}}
    wf["2"] = {"class_type": "LTXAVTextEncoderLoader",
               "inputs": {"text_encoder": GEMMA_NAME, "ckpt_name": CKPT_NAME,
                          "device": "default"}}
    wf["3"] = {"class_type": "LTXVAudioVAELoader",
               "inputs": {"ckpt_name": CKPT_NAME}}
    wf["4"] = {"class_type": "CLIPTextEncode",
               "inputs": {"clip": ["2", 0], "text": prompt_text}}
    wf["5"] = {"class_type": "CLIPTextEncode",
               "inputs": {"clip": ["2", 0], "text": negative_text}}
    wf["6"] = {"class_type": "LTXVConditioning",
               "inputs": {"positive": ["4", 0], "negative": ["5", 0],
                          "frame_rate": float(fps)}}
    wf["7"] = {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["1", 0], "lora_name": LORA_NAME,
                          "strength_model": LORA_STRENGTH}}

    # ---- stage 1 latent (half resolution) ----
    wf["8"] = {"class_type": "EmptyLTXVLatentVideo",
               "inputs": {"width": half_w, "height": half_h,
                          "length": num_frames, "batch_size": 1}}
    video_latent = ["8", 0]
    if image_name:
        wf["9"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        wf["10"] = {"class_type": "ImageScale",
                    "inputs": {"image": ["9", 0], "upscale_method": "lanczos",
                               "width": half_w, "height": half_h,
                               "crop": "center"}}
        wf["11"] = {"class_type": "LTXVPreprocess",
                    "inputs": {"image": ["10", 0], "img_compression": 22}}
        wf["12"] = {"class_type": "LTXVImgToVideoInplace",
                    "inputs": {"vae": ["1", 2], "image": ["11", 0],
                               "latent": ["8", 0], "strength": 1.0,
                               "bypass": False}}
        video_latent = ["12", 0]
    wf["13"] = {"class_type": "LTXVEmptyLatentAudio",
                "inputs": {"frames_number": num_frames,
                           "frame_rate": int(round(fps)), "batch_size": 1,
                           "audio_vae": ["3", 0]}}
    wf["14"] = {"class_type": "LTXVConcatAVLatent",
                "inputs": {"video_latent": video_latent,
                           "audio_latent": ["13", 0]}}

    # ---- stage 1 sampling ----
    wf["15"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    wf["16"] = {"class_type": "CFGGuider",
                "inputs": {"model": ["7", 0], "positive": ["6", 0],
                           "negative": ["6", 1], "cfg": GUIDER_CFG}}
    wf["17"] = {"class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler_ancestral_cfg_pp"}}
    wf["18"] = {"class_type": "ManualSigmas",
                "inputs": {"sigmas": STAGE1_SIGMAS}}
    wf["19"] = {"class_type": "SamplerCustomAdvanced",
                "inputs": {"noise": ["15", 0], "guider": ["16", 0],
                           "sampler": ["17", 0], "sigmas": ["18", 0],
                           "latent_image": ["14", 0]}}

    # ---- latent upscale x2 ----
    wf["20"] = {"class_type": "LTXVSeparateAVLatent",
                "inputs": {"av_latent": ["19", 0]}}
    wf["21"] = {"class_type": "LatentUpscaleModelLoader",
                "inputs": {"model_name": UPSCALER_NAME}}
    wf["22"] = {"class_type": "LTXVLatentUpsampler",
                "inputs": {"samples": ["20", 0],
                           "upscale_model": ["21", 0], "vae": ["1", 2]}}
    wf["23"] = {"class_type": "LTXVConcatAVLatent",
                "inputs": {"video_latent": ["22", 0],
                           "audio_latent": ["20", 1]}}

    # ---- stage 2 sampling (refinement) ----
    wf["24"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    wf["25"] = {"class_type": "CFGGuider",
                "inputs": {"model": ["7", 0], "positive": ["6", 0],
                           "negative": ["6", 1], "cfg": GUIDER_CFG}}
    wf["26"] = {"class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler_cfg_pp"}}
    wf["27"] = {"class_type": "ManualSigmas",
                "inputs": {"sigmas": STAGE2_SIGMAS}}
    wf["28"] = {"class_type": "SamplerCustomAdvanced",
                "inputs": {"noise": ["24", 0], "guider": ["25", 0],
                           "sampler": ["26", 0], "sigmas": ["27", 0],
                           "latent_image": ["23", 0]}}

    # ---- decode ----
    wf["29"] = {"class_type": "LTXVSeparateAVLatent",
                "inputs": {"av_latent": ["28", 0]}}
    wf["30"] = {"class_type": "VAEDecode",
                "inputs": {"samples": ["29", 0], "vae": ["1", 2]}}
    wf["31"] = {"class_type": "LTXVAudioVAEDecode",
                "inputs": {"samples": ["29", 1], "audio_vae": ["3", 0]}}
    wf["32"] = {"class_type": "CreateVideo",
                "inputs": {"images": ["30", 0], "audio": ["31", 0],
                           "fps": float(fps)}}
    wf["33"] = {"class_type": "SaveVideo",
                "inputs": {"video": ["32", 0],
                           "filename_prefix": "pinkcherry",
                           "format": "mp4", "codec": "h264"}}
    return wf


def run_workflow(workflow):
    started = time.time()
    client_id = uuid.uuid4().hex
    payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode()
    req = urllib.request.Request(COMFYUI_URL + "/prompt", data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"ComfyUI /prompt HTTP {e.code}: {body}")
    if resp.get("node_errors"):
        raise RuntimeError(f"Workflow validation errors: {resp['node_errors']}")
    prompt_id = resp["prompt_id"]
    log(f"Queued ComfyUI prompt {prompt_id}")

    deadline = time.time() + JOB_TIMEOUT_SEC
    while time.time() < deadline:
        time.sleep(2)
        with urllib.request.urlopen(
                COMFYUI_URL + f"/history/{prompt_id}", timeout=30) as r:
            history = json.loads(r.read())
        if prompt_id not in history:
            continue
        entry = history[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            msgs = [m for m in status.get("messages", [])
                    if m and m[0] == "execution_error"]
            raise RuntimeError(f"ComfyUI execution error: {msgs}")
        if status.get("completed"):
            files = glob.glob(os.path.join(OUTPUT_DIR, "**", "pinkcherry*.mp4"),
                              recursive=True)
            files = [f for f in files if os.path.getmtime(f) >= started - 5]
            if not files:
                raise RuntimeError("Workflow completed but produced no video file")
            newest = max(files, key=os.path.getmtime)
            with open(newest, "rb") as f:
                return f.read()
    raise RuntimeError(f"Workflow timed out after {JOB_TIMEOUT_SEC}s")


# ------------------------------------------------------------------- handler

def handler(job):
    job_input = job.get("input", {}) or {}

    prompt = (job_input.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required"}
    negative = job_input.get("negative_prompt") or DEFAULT_NEGATIVE
    image_b64 = job_input.get("image_base64")

    width = int(job_input.get("width", DEFAULT_WIDTH))
    height = int(job_input.get("height", DEFAULT_HEIGHT))
    width = max(32, (width // 32) * 32)
    height = max(32, (height // 32) * 32)
    num_frames = int(job_input.get("num_frames", DEFAULT_FRAMES))
    num_frames = ((max(9, num_frames) - 1) // 8) * 8 + 1
    fps = float(job_input.get("frame_rate", DEFAULT_FPS))
    seed_in = job_input.get("seed", -1)
    if seed_in is None or int(seed_in) < 0:
        seed = random.randint(0, 2**31 - 1)
    else:
        seed = int(seed_in)

    job_tag = uuid.uuid4().hex[:8]
    image_name = None
    try:
        if image_b64:
            image_name = save_input_image(image_b64, f"{job_tag}_start.png")
        workflow = build_workflow(prompt, negative, image_name,
                                  width, height, num_frames, fps, seed)
        video_bytes = run_workflow(workflow)
    finally:
        if image_name:
            try:
                os.remove(os.path.join(INPUT_DIR, image_name))
            except OSError:
                pass

    return {
        "video_base64": base64.b64encode(video_bytes).decode(),
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": num_frames,
        "seed": seed,
        "model": MODEL_LABEL,
        "has_audio": True,
        "mode": "ltx-i2v" if image_name else "ltx-t2v",
    }


download_models()
start_comfyui()
print("Model loaded.", flush=True)
runpod.serverless.start({"handler": handler})
