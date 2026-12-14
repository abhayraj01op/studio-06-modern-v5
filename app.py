"""AI Studio 06 — Modern Fast Edition 2026 (Pro v6)
- Kaggle T4 & Colab Disk-Safe Engine (1-Model-at-a-Time VRAM + Disk Guard + Offline Drive Cache Load)
- Colab Native Drive Mount + Kaggle Localhost OAuth (Syncs with Existing AI_Studio_Master_Hub)
- Smart Single-Fallback Public Tunnel (Gradio Live -> Cloudflare -> Pinggy)
- Wan 2.1 (1.3B) T4 VAE Tiling/Slicing + CRF-18 Sharp HD Export + RealVisXL VAE Tiling + Broadcast Audio Mastering
- 1-Click Presets for All 5 AI Influencers (Riya, Maya, Alina, Kiara, Zara) + 1-Click Photo/Video + Voice Assembler
"""
import os, gc, re, glob, shutil, traceback, subprocess, datetime, time, asyncio, select, warnings
warnings.filterwarnings("ignore")

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

IS_KAGGLE = os.path.isdir("/kaggle/working")
_HUB_BASE = "/kaggle/working/AI_Studio_Master_Hub" if IS_KAGGLE else os.path.abspath("AI_Studio_Master_Hub")
os.environ["HF_HOME"] = os.path.join(_HUB_BASE, "99_model_cache")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

try:
    from transformers import logging as _hf_logging
    _hf_logging.set_verbosity_error()
except Exception:
    pass

import numpy as np
from PIL import Image
import gradio as gr

try:
    import torch
except Exception:
    torch = None

HUB = _HUB_BASE
SUBFOLDERS = {
    "faces": "00_reference_faces",
    "ref_voices": "00_reference_voices",
    "scripts": "01_scripts",
    "prompts": "02_visual_prompts",
    "voices": "02_voices",
    "images": "03_images",
    "raw_videos": "04_raw_videos",
    "music": "05_music",
    "captions": "06_captions_hashtags",
    "exports": "07_final_exports",
    "cache": "99_model_cache",
}
for _f in SUBFOLDERS.values():
    os.makedirs(os.path.join(HUB, _f), exist_ok=True)

def _ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def _err():
    return f"❌ Error Details:\n{traceback.format_exc()}"

def disk_status():
    try:
        target = "/kaggle/working" if IS_KAGGLE else os.getcwd()
        total, used, free = shutil.disk_usage(target)
        return f"💾 Disk: {used/1e9:.1f}/{total/1e9:.1f} GB used ({free/1e9:.1f} GB free)"
    except Exception:
        return "💾 Disk: unknown"

# ------------------------------------------------------------------ Google Drive Live Sync (Colab Native + Kaggle OAuth)
DRIVE = {"mode": None, "gauth": None, "drive": None, "root_id": None, "ids": {}, "colab_dir": None}
SECRETS_PATH = "/kaggle/working/client_secrets.json" if IS_KAGGLE else "client_secrets.json"

def _find_secrets():
    if os.path.exists(SECRETS_PATH):
        return SECRETS_PATH
    for p in glob.glob("/kaggle/input/**/client_secrets*.json", recursive=True):
        shutil.copy(p, SECRETS_PATH)
        return SECRETS_PATH
    return None

def drive_status():
    if DRIVE["mode"] == "colab":
        return "✅ Google Drive Sync: CONNECTED via Colab Native Mount (/content/drive/MyDrive/AI_Studio_Master_Hub)"
    if DRIVE["drive"]:
        return "✅ Google Drive Sync: LIVE CONNECTED (AI_Studio_Master_Hub)"
    return "⚪ Storage Mode: Local Hub + Direct Download (Connect Google Drive below to sync & load cached models)"

def drive_connect_colab_native():
    try:
        if os.path.isdir("/content/drive/MyDrive"):
            cdir = "/content/drive/MyDrive/AI_Studio_Master_Hub"
            for sub in SUBFOLDERS.values():
                os.makedirs(os.path.join(cdir, sub), exist_ok=True)
            DRIVE["mode"] = "colab"
            DRIVE["colab_dir"] = cdir
            pulled = _pull_small_assets_from_drive()
            imgs = [f for f in list_hub_files("images") if f != "None"]
            vids = [f for f in list_hub_files("raw_videos") if f != "None"]
            voices = list_hub_files("voices")
            music = list_hub_files("music")
            return (
                f"✅ Colab Drive Connected! Existing AI_Studio_Master_Hub synced ({pulled} assets loaded).",
                drive_status(),
                gr.update(choices=imgs),
                gr.update(choices=vids),
                gr.update(choices=voices, value=voices[0]),
                gr.update(choices=music, value=music[0]),
            )
        return (
            "ℹ️ Colab par pehle notebook cell me `from google.colab import drive; drive.mount('/content/drive')` chalayein, ya neeche Step 1 & 2 se OAuth connect karein.",
            drive_status(),
            gr.update(), gr.update(), gr.update(), gr.update(),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update()

def drive_step1(upload):
    try:
        from pydrive2.auth import GoogleAuth
        if upload is not None:
            shutil.copy(upload if isinstance(upload, str) else upload.name, SECRETS_PATH)
        path = _find_secrets()
        if not path:
            return "❌ Pehle `client_secrets.json` upload karein (ya Kaggle Dataset me attach karein)."
        gauth = GoogleAuth(settings={
            "client_config_backend": "file",
            "client_config_file": path,
            "oauth_scope": ["https://www.googleapis.com/auth/drive"],
            "get_refresh_token": True,
        })
        gauth.GetFlow()
        gauth.flow.redirect_uri = "http://localhost"
        url = gauth.GetAuthUrl()
        DRIVE["gauth"] = gauth
        return (
            f"1. **[Is Link par Click Karke Google Sign-In Karein]({url})**\n"
            f"2. Allow dabane ke baad browser me page load nahi hoga ('localhost refused to connect')—**browser ke address bar se poora URL copy karke** neeche Step 2 box me paste karein."
        )
    except Exception:
        return _err()

def _get_or_create(drive, title, parent=None):
    q = f"title='{title}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    q += f" and '{parent}' in parents" if parent else " and 'root' in parents"
    found = drive.ListFile({"q": q}).GetList()
    if found:
        return found[0]["id"]
    meta = {"title": title, "mimeType": "application/vnd.google-apps.folder"}
    if parent:
        meta["parents"] = [{"id": parent}]
    f = drive.CreateFile(meta); f.Upload()
    return f["id"]

def _list_children(parent):
    return DRIVE["drive"].ListFile({"q": f"'{parent}' in parents and trashed=false"}).GetList()

def _pull_small_assets_from_drive():
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        n = 0
        for key in ["faces", "scripts", "prompts", "voices", "music"]:
            src_dir = os.path.join(DRIVE["colab_dir"], SUBFOLDERS[key])
            dst_dir = os.path.join(HUB, SUBFOLDERS[key])
            for p in glob.glob(os.path.join(src_dir, "*")):
                if os.path.isfile(p):
                    t = os.path.join(dst_dir, os.path.basename(p))
                    if not os.path.exists(t):
                        shutil.copy(p, t); n += 1
        return n
    if not DRIVE["drive"]:
        return 0
    n = 0
    for key in ["faces", "scripts", "prompts", "voices", "music"]:
        dest = os.path.join(HUB, SUBFOLDERS[key])
        try:
            for f in _list_children(DRIVE["ids"][key]):
                if f["mimeType"] != "application/vnd.google-apps.folder":
                    t = os.path.join(dest, f["title"])
                    if not os.path.exists(t):
                        f.GetContentFile(t); n += 1
        except Exception:
            pass
    return n

def _upload(path, key):
    f = DRIVE["drive"].CreateFile({"title": os.path.basename(path), "parents": [{"id": DRIVE["ids"][key]}]})
    f.SetContentFile(path); f.Upload()

def save_and_sync(local_path, subfolder_key):
    dest_dir = os.path.join(HUB, SUBFOLDERS[subfolder_key])
    if os.path.dirname(os.path.abspath(local_path)) != os.path.abspath(dest_dir):
        dest = os.path.join(dest_dir, os.path.basename(local_path))
        shutil.copy(local_path, dest); local_path = dest
    note = "💾 Saved locally"
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        try:
            c_dest = os.path.join(DRIVE["colab_dir"], SUBFOLDERS[subfolder_key], os.path.basename(local_path))
            shutil.copy(local_path, c_dest); note += " + ☁️ synced to Colab Drive"
        except Exception as e:
            note += f" (Drive sync note: {e})"
    elif DRIVE["drive"]:
        try:
            _upload(local_path, subfolder_key); note += " + ☁️ synced to Drive"
        except Exception as e:
            note += f" (Drive sync note: {e})"
    return local_path, f"{note}: {local_path}"

def list_hub_files(key):
    folder = os.path.join(HUB, SUBFOLDERS[key])
    files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(folder, "*")) if os.path.isfile(p)], reverse=True)
    return ["None"] + files

def refresh_hub_assets():
    pulled = _pull_small_assets_from_drive()
    imgs = [f for f in list_hub_files("images") if f != "None"]
    vids = [f for f in list_hub_files("raw_videos") if f != "None"]
    voices = list_hub_files("voices")
    music = list_hub_files("music")
    return (
        f"🔄 Hub refreshed! Pulled {pulled} assets. Images: {len(imgs)}, Videos: {len(vids)}, Voices: {len(voices)-1}, BGM: {len(music)-1}.",
        gr.update(choices=imgs),
        gr.update(choices=vids),
        gr.update(choices=voices, value=voices[0]),
        gr.update(choices=music, value=music[0]),
    )

def drive_step2(code_or_url):
    try:
        from pydrive2.drive import GoogleDrive
        if DRIVE["gauth"] is None:
            return "❌ Pehle Step 1 chalayein.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update()
        raw = (code_or_url or "").strip()
        if "code=" in raw:
            raw = raw.split("code=")[1].split("&")[0]
        if not raw:
            return "❌ Verification URL ya code khali hai.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update()
        DRIVE["gauth"].Auth(raw)
        drive = GoogleDrive(DRIVE["gauth"])
        root = _get_or_create(drive, "AI_Studio_Master_Hub")
        DRIVE.update(mode="pydrive", drive=drive, root_id=root, ids={k: _get_or_create(drive, v, root) for k, v in SUBFOLDERS.items()})
        n = 0
        for k, v in SUBFOLDERS.items():
            if k == "cache":
                continue
            for p in glob.glob(os.path.join(HUB, v, "*")):
                if os.path.isfile(p):
                    _upload(p, k); n += 1
        pulled = _pull_small_assets_from_drive()
        imgs = [f for f in list_hub_files("images") if f != "None"]
        vids = [f for f in list_hub_files("raw_videos") if f != "None"]
        voices = list_hub_files("voices")
        music = list_hub_files("music")
        return (
            f"✅ Connected! Existing AI_Studio_Master_Hub live on Drive. Synced {n} files & pulled {pulled} assets.",
            drive_status(),
            gr.update(choices=imgs),
            gr.update(choices=vids),
            gr.update(choices=voices, value=voices[0] if voices else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update()

# ------------------------------------------------------------------ Disk-Safe Model Cache (< 19.5GB Protection)
def _free_local_model_cache(keep_model_ids=None):
    keep_folders = {"models--" + m.replace("/", "--") for m in (keep_model_ids or [])}
    hub_cache = os.path.join(HUB, SUBFOLDERS["cache"], "hub")
    if not os.path.isdir(hub_cache):
        return
    for entry in os.listdir(hub_cache):
        if entry.startswith("models--") and entry not in keep_folders:
            shutil.rmtree(os.path.join(hub_cache, entry), ignore_errors=True)
    for root, _, files in os.walk(hub_cache):
        for fn in files:
            if fn.endswith((".incomplete", ".lock")):
                try:
                    os.remove(os.path.join(root, fn))
                except Exception:
                    pass

def _ensure_disk_space_for(model_id, min_free_gb=14.0):
    try:
        target = "/kaggle/working" if IS_KAGGLE else os.getcwd()
        _, _, free = shutil.disk_usage(target)
        if free / 1e9 < min_free_gb:
            _free_local_model_cache(keep_model_ids=[model_id])
    except Exception:
        pass

def _is_model_cached_locally(model_id):
    folder_name = "models--" + model_id.replace("/", "--")
    base = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.exists(os.path.join(base, "model_index.json")) or os.path.exists(os.path.join(base, "config.json")):
        return True
    snap_root = os.path.join(base, "snapshots")
    if os.path.isdir(snap_root):
        for snap in os.listdir(snap_root):
            sp = os.path.join(snap_root, snap)
            if os.path.isdir(sp) and any(os.scandir(sp)):
                return True
    return False

def _ensure_model_from_drive(model_id):
    _ensure_disk_space_for(model_id, min_free_gb=14.0)
    folder_name = "models--" + model_id.replace("/", "--")
    local_dir = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.isdir(local_dir) and any(os.scandir(local_dir)):
        return
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        c_dir = os.path.join(DRIVE["colab_dir"], SUBFOLDERS["cache"], "hub", folder_name)
        if os.path.isdir(c_dir):
            shutil.copytree(c_dir, local_dir, dirs_exist_ok=True)
        return
    if not DRIVE["drive"]:
        return
    try:
        hub_folders = [f for f in _list_children(DRIVE["ids"]["cache"]) if f["title"] == "hub"]
        if not hub_folders:
            return
        model_folders = [f for f in _list_children(hub_folders[0]["id"]) if f["title"] == folder_name]
        if not model_folders:
            return
        def walk(fid, dest):
            os.makedirs(dest, exist_ok=True)
            for f in _list_children(fid):
                t = os.path.join(dest, f["title"])
                if f["mimeType"] == "application/vnd.google-apps.folder":
                    walk(f["id"], t)
                elif not os.path.exists(t):
                    f.GetContentFile(t)
        walk(model_folders[0]["id"], local_dir)
    except Exception:
        pass

def gpu_status():
    if torch is None or not torch.cuda.is_available():
        return "🖥️ GPU: CPU Mode | " + disk_status()
    parts = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        parts.append(f"GPU{i}: {(total-free)/1e9:.1f}/{total/1e9:.1f}GB")
    return "🖥️ " + " | ".join(parts) + " | " + disk_status()

_PIPES = {}
def _use(name, loader):
    if name not in _PIPES:
        _PIPES.clear(); gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _PIPES[name] = loader()
    return _PIPES[name]

def clear_vram_and_disk():
    _PIPES.clear(); gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    _free_local_model_cache(keep_model_ids=[])
    return "🧹 VRAM + Temp Cache cleared! " + gpu_status()

# ------------------------------------------------------------------ 1-Click Presets (All 5 AI Influencers + Cartoon/Cinema)
MODERN_PRESETS = {
    "Custom / Manual Prompt": None,
    "💃 AI Influencer: Alina Kapoor (Fashion & Lifestyle — 9:16)": (
        "Alina Kapoor, 23-year-old stylish North Indian woman, soft wavy dark hair, pastel chikankari kurti, oxidized jhumkas, sunlit modern Indian cafe, candid selfie portrait, natural skin pores, 35mm lens",
        "9:16 Vertical (768x1344)",
        "hi-IN-SwaraNeural",
    ),
    "💃 AI Influencer: Riya Verma (Tech & Smart AI — 9:16)": (
        "Riya Verma, 24-year-old confident Indian woman, neat shoulder-length hair, gold hoop earrings, smart-casual blazer over white tee, modern Bangalore workspace with warm lamp, candid DSLR photo",
        "9:16 Vertical (768x1344)",
        "hi-IN-AnanyaNeural",
    ),
    "💃 AI Influencer: Maya Thapa (Fitness & Morning Routine — 9:16)": (
        "Maya Thapa, 25-year-old athletic Himalayan-Indian woman, high ponytail, glowing natural skin, pastel athleisure set, sunlit balcony with green plants, natural daylight",
        "9:16 Vertical (768x1344)",
        "hi-IN-SwaraNeural",
    ),
    "💃 AI Influencer: Kiara Mehta (Skincare & Beauty UGC — 9:16)": (
        "Kiara Mehta, 24-year-old radiant Indian woman, sleek bun, dewy natural no-makeup skin, soft beige linen top, bright vanity mirror daylight, authentic skin texture",
        "9:16 Vertical (768x1344)",
        "hi-IN-AnanyaNeural",
    ),
    "💃 AI Influencer: Zara Khan (Travel & Street Food — 9:16)": (
        "Zara Khan, 25-year-old expressive Indian creator, open dark curls, denim jacket over black top, golden-hour heritage street backdrop, candid warm smile",
        "9:16 Vertical (768x1344)",
        "hi-IN-SwaraNeural",
    ),
    "🧸 3D Pixar / Disney Kids Story Frame (16:9)": (
        "3D Pixar Disney animated movie still, cute Indian village child and friendly dog, expressive big eyes, warm golden-hour sunlight, vibrant colorful storybook background, 8k",
        "16:9 Horizontal (1344x768)",
        "hi-IN-SwaraNeural",
    ),
    "🎬 Cinematic Documentary / Mystery Scene (16:9)": (
        "Cinematic documentary film frame, moody golden-hour rim light, shallow depth of field, 35mm film grain, ultra-detailed realism, 8k",
        "16:9 Horizontal (1344x768)",
        "hi-IN-MadhurNeural",
    ),
}

def apply_modern_preset(preset_name):
    cfg = MODERN_PRESETS.get(preset_name)
    if not cfg:
        return gr.update(), gr.update(), gr.update()
    return cfg[0], cfg[1], cfg[2]

# ------------------------------------------------------------------ Image Engine (RealVisXL_V5.0 + T4 VAE Tiling)
def _load_realvis():
    _ensure_model_from_drive("SG161222/RealVisXL_V5.0")
    local_only = _is_model_cached_locally("SG161222/RealVisXL_V5.0")
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=local_only,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    return pipe

def generate_modern_image(prompt, neg_prompt, aspect, steps, seed):
    try:
        if not (prompt or "").strip():
            return None, None, "❌ Prompt likhein ya upar 1-Click Preset chunein."
        w, h = (768, 1344) if "9:16" in aspect else ((1344, 768) if "16:9" in aspect else (1024, 1024))
        gen = torch.Generator(device="cpu").manual_seed(int(seed)) if (torch is not None and int(seed) >= 0) else None
        pipe = _use("realvis", _load_realvis)
        neg = (neg_prompt or "").strip() or "plastic skin, waxy, airbrushed, cgi, deformed face, extra fingers, blurry, watermark"
        img = pipe(prompt=prompt.strip(), negative_prompt=neg, width=w, height=h, num_inference_steps=int(steps), guidance_scale=5.5, generator=gen).images[0]
        out = os.path.join(HUB, SUBFOLDERS["images"], f"modern_img_{_ts()}.png")
        img.save(out, optimize=True)
        path, note = save_and_sync(out, "images")
        return path, path, f"✅ Crisp HD Image Ready ({w}x{h})! {note}"
    except Exception:
        return None, None, _err()

# ------------------------------------------------------------------ Video Engine (Wan 2.1 1.3B — T4 Safe VAE Tiling + CRF-18 Sharp HD)
def _load_wan21():
    _ensure_model_from_drive("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    local_only = _is_model_cached_locally("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    from diffusers import WanPipeline
    pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.float16, local_files_only=local_only)
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "vae"):
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
    return pipe

def generate_wan_video(prompt, vid_aspect, steps, num_frames):
    try:
        if not (prompt or "").strip():
            return None, "❌ Video prompt likhein."
        from diffusers.utils import export_to_video
        is_vert = "9:16" in vid_aspect
        w, h = (480, 832) if is_vert else (832, 480)
        up_wh = (720, 1280) if is_vert else (1280, 720)
        pipe = _use("wan21", _load_wan21)
        frames = pipe(
            prompt=prompt.strip(),
            negative_prompt="blurry, distorted, jittery, low quality, watermark, deformed",
            num_inference_steps=int(steps),
            height=h,
            width=w,
            num_frames=int(num_frames),
            guidance_scale=5.0,
        ).frames[0]
        raw_out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"_raw_wan_{_ts()}.mp4")
        out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"wan21_HD_{_ts()}.mp4")
        export_to_video(frames, raw_out, fps=16)
        # Sharp Lanczos HD Upscale + CRF-18 H.264 encode
        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_out, "-vf", f"scale={up_wh[0]}:{up_wh[1]}:flags=lanczos,unsharp=5:5:0.8:3:3:0.4", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
            check=True, capture_output=True
        )
        os.remove(raw_out)
        path, note = save_and_sync(out, "raw_videos")
        return path, f"🎬 Wan 2.1 HD Video Ready ({up_wh[0]}x{up_wh[1]}, CRF-18)! {note}"
    except Exception:
        return None, _err()

# ------------------------------------------------------------------ Voiceover Engine (Edge-TTS + Broadcast Loudness Mastering)
def generate_voice(text_in, voice_id, rate_str="-2%", pitch_str="-1Hz"):
    try:
        if not (text_in or "").strip():
            return None, "❌ Voiceover text likhein."
        import edge_tts
        txt = re.sub(r"\s+", " ", text_in.strip())
        txt = re.sub(r"([.!?])\s+", r"\1 ... ", txt)
        out = os.path.join(HUB, SUBFOLDERS["voices"], f"voice_{_ts()}.mp3")
        async def _run():
            await edge_tts.Communicate(txt, voice=voice_id, rate=rate_str or "-2%", pitch=pitch_str or "-1Hz").save(out)
        asyncio.run(_run())
        try:
            from pydub import AudioSegment
            seg = AudioSegment.from_file(out)
            if seg.dBFS != float("-inf"):
                seg = seg.apply_gain(max(-12.0, min(16.0, -15.5 - seg.dBFS)))
                seg.export(out, format="mp3", bitrate="320k")
        except Exception:
            pass
        path, note = save_and_sync(out, "voices")
        return path, f"🎙️ Studio HQ Voice Ready (320k MP3, -15.5 dBFS)! {note}"
    except Exception:
        return None, _err()

# ------------------------------------------------------------------ 1-Click Quick Reel / Video Combiner (Zero Face Stretch + 1080p CRF-18)
def _smart_crop_pil(im, target_w, target_h):
    src_w, src_h = im.size
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h
    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        im = im.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(src_w / target_ratio)
        top = max(0, int((src_h - new_h) * 0.25))
        im = im.crop((0, top, src_w, min(src_h, top + new_h)))
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)

def quick_assemble_reel(selected_imgs, selected_vids, voice_in, bgm_saved, bgm_vol, aspect_out, ken_burns):
    try:
        from moviepy.editor import ImageClip, VideoFileClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips, concatenate_audioclips
        media = []
        for fn in (selected_vids or []):
            p = os.path.join(HUB, SUBFOLDERS["raw_videos"], fn)
            if os.path.exists(p):
                media.append(("vid", p))
        for fn in (selected_imgs or []):
            p = os.path.join(HUB, SUBFOLDERS["images"], fn)
            if os.path.exists(p):
                media.append(("img", p))
        if not media:
            return None, "❌ Kam se kam 1 Image ya Wan 2.1 Video select karein."

        target_w, target_h = (1080, 1920) if "9:16" in aspect_out else (1920, 1080)
        voice_path = voice_in if isinstance(voice_in, str) else (voice_in.name if voice_in else None)
        music_path = os.path.join(HUB, SUBFOLDERS["music"], bgm_saved) if (bgm_saved and bgm_saved != "None") else None

        tracks, total_dur = [], 0.0
        if voice_path and os.path.exists(voice_path):
            vc = AudioFileClip(voice_path); tracks.append(vc); total_dur = max(total_dur, vc.duration)
        if music_path and os.path.exists(music_path):
            mc = AudioFileClip(music_path).volumex(float(bgm_vol) * (0.70 if tracks else 1.0))
            if total_dur > 0:
                if mc.duration < total_dur:
                    mc = concatenate_audioclips([mc] * (int(total_dur // mc.duration) + 1))
                mc = mc.subclip(0, total_dur)
            else:
                total_dur = mc.duration
            tracks.append(mc)
        if total_dur <= 0:
            total_dur = len(media) * 3.5

        per_dur = max(2.0, total_dur / len(media))
        clips = []
        for idx, (kind, p) in enumerate(media):
            if kind == "vid":
                c = VideoFileClip(p).without_audio()
                if c.duration < per_dur:
                    c = concatenate_videoclips([c] * (int(per_dur // c.duration) + 1))
                c = c.subclip(0, per_dur).resize(height=target_h)
                if c.size[0] > target_w:
                    x1 = (c.size[0] - target_w) // 2
                    c = c.crop(x1=x1, y1=0, x2=x1 + target_w, y2=target_h)
                else:
                    c = c.resize(newsize=(target_w, target_h))
            else:
                crop_im = _smart_crop_pil(Image.open(p).convert("RGB"), target_w, target_h)
                tmp_p = os.path.join(HUB, SUBFOLDERS["exports"], f"_s06_crop_{idx}_{_ts()}.png")
                crop_im.save(tmp_p)
                c = ImageClip(tmp_p).set_duration(per_dur)
                if ken_burns:
                    d = 1 if idx % 2 == 0 else -1
                    c = c.resize(lambda t, d=d, dur=per_dur: 1.0 + 0.06 * (t / dur) if d == 1 else 1.06 - 0.06 * (t / dur))
                    c = c.crop(x_center=c.size[0]/2, y_center=c.size[1]/2, width=target_w, height=target_h)
            clips.append(c)

        final_v = concatenate_videoclips(clips, method="compose").subclip(0, total_dur)
        if tracks:
            final_v = final_v.set_audio(CompositeAudioClip(tracks))
        out_mp4 = os.path.join(HUB, SUBFOLDERS["exports"], f"STUDIO06_1080P_{_ts()}.mp4")
        final_v.write_videofile(
            out_mp4,
            fps=30,
            codec="libx264",
            audio_codec="aac",
            audio_bitrate="256k",
            ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"],
            verbose=False,
            logger=None,
        )
        for f_tmp in glob.glob(os.path.join(HUB, SUBFOLDERS["exports"], "_s06_crop_*.png")):
            try:
                os.remove(f_tmp)
            except Exception:
                pass
        path, note = save_and_sync(out_mp4, "exports")
        return path, f"🚀 1080p HD Final Video Ready! {note}"
    except Exception:
        return None, _err()

# ------------------------------------------------------------------ Dark Gold Pro UI (Consistent with Studios 00–05)
CSS = """
:root, .dark, body, html, gradio-app, .gradio-container, .main, .wrap, .contain {
  --body-background-fill:#090b10 !important; --background-fill-primary:#111622 !important;
  --background-fill-secondary:#111622 !important; --block-background-fill:#111622 !important;
  --block-border-color:#243049 !important; --input-background-fill:#182030 !important;
  --input-border-color:#2d3b59 !important; --body-text-color:#f8fafc !important;
  --block-label-text-color:#fbbf24 !important; --block-title-text-color:#fbbf24 !important;
  --button-primary-background-fill:#f59e0b !important; --button-primary-text-color:#000000 !important;
  --button-secondary-background-fill:#182030 !important; --button-secondary-text-color:#f8fafc !important;
  background-color:#090b10 !important; color:#f8fafc !important;
}
.gradio-container .block, .gradio-container .form, .gradio-container .panel, .gradio-container .tabitem { background:#111622 !important; border-color:#243049 !important; color:#f8fafc !important; }
.gradio-container input, .gradio-container textarea, .gradio-container select { background:#182030 !important; color:#f8fafc !important; border-color:#2d3b59 !important; }
.gradio-container label span, .gradio-container .label-wrap span { color:#fbbf24 !important; font-weight:600 !important; }
.gradio-container button.primary { background:#f59e0b !important; color:#000000 !important; font-weight:700 !important; }
.gradio-container button.secondary { background:#182030 !important; color:#f8fafc !important; border:1px solid #2d3b59 !important; }
.gradio-container .tab-nav button.selected { background:#182030 !important; color:#fbbf24 !important; border-bottom:2px solid #f59e0b !important; }
.gradio-container input[type="checkbox"], .gradio-container input[type="radio"] { appearance: auto !important; -webkit-appearance: checkbox !important; accent-color:#f59e0b !important; width:18px !important; height:18px !important; }
#hdr h1 { color:#fbbf24 !important; margin:0; }
"""

def _studio_theme():
    return gr.themes.Base(primary_hue="amber", neutral_hue="slate").set(
        body_background_fill="#090b10", body_background_fill_dark="#090b10",
        background_fill_primary="#111622", background_fill_primary_dark="#111622",
        block_background_fill="#111622", block_background_fill_dark="#111622",
        input_background_fill="#182030", input_background_fill_dark="#182030",
        body_text_color="#f8fafc", body_text_color_dark="#f8fafc",
        block_label_text_color="#fbbf24", block_label_text_color_dark="#fbbf24",
        button_primary_background_fill="#f59e0b", button_primary_background_fill_dark="#f59e0b",
        button_primary_text_color="#000000", button_primary_text_color_dark="#000000",
    )

def build_ui():
    import inspect
    kw = {"title": "AI Studio 06 — Modern Fast Edition 2026 (Pro v6)"}
    bp = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in bp: kw["theme"] = _studio_theme()
    if "css" in bp: kw["css"] = CSS
    with gr.Blocks(**kw) as demo:
        gr.HTML(f"<style>{CSS}</style><script>document.documentElement.classList.add('dark');document.body.classList.add('dark');</script>")
        with gr.Row(elem_id="hdr"):
            gr.Markdown("# ⚡ AI Studio 06 — Modern Fast Edition 2026 (Pro v6)\n**Wan 2.1 (1.3B) HD Video + RealVisXL V5.0 + All 5 AI Influencers Presets + 1-Click 1080p Combiner (T4 & Disk Safe)**")
            with gr.Column(scale=0, min_width=320):
                clr_btn = gr.Button("🧹 Clear VRAM & Temp Cache", variant="secondary")
                gpu_box = gr.Textbox(value=gpu_status(), show_label=False, interactive=False)
        banner = gr.Textbox(value=drive_status(), show_label=False, interactive=False)
        clr_btn.click(clear_vram_and_disk, None, gpu_box)

        with gr.Accordion("☁️ Google Drive Sync (Colab + Kaggle Both) & Shared Master Hub", open=False):
            with gr.Row():
                colab_btn = gr.Button("⚡ 1-Click Connect (For Google Colab Users)", variant="secondary")
                colab_msg = gr.Textbox(label="Colab Drive Note", interactive=False, scale=2)
            gr.Markdown("**Kaggle / Manual OAuth Connect (Upload `client_secrets.json`):**")
            with gr.Row():
                secrets = gr.File(label="client_secrets.json (auto-detected if attached)", file_types=[".json"], height=85)
                with gr.Column():
                    s1 = gr.Button("Step 1: Generate Google Sign-In Link", variant="primary")
                    link = gr.Markdown()
            with gr.Row():
                code = gr.Textbox(label="Step 2: Paste Verification URL or Code", placeholder="http://localhost/?code=4/0A... ya sirf code paste karein", scale=2)
                s2 = gr.Button("Connect & Sync Drive Hub", variant="primary", scale=1)
            dmsg = gr.Textbox(label="Drive status", interactive=False)
            ref_btn = gr.Button("♻️ Refresh Hub Assets", variant="secondary")
            s1.click(drive_step1, secrets, link)

        with gr.Tabs():
            # TAB 1: FAST PHOTO GENERATOR
            with gr.Tab("📸 1. Fast Photo & Influencer Generator"):
                gr.Markdown("💡 **1-Click Character / Channel Preset** chunein (`Alina`, `Riya`, `Maya`, `Kiara`, `Zara`, ya `Cartoon`)—prompt, ratio, aur voice apne aap set ho jayenge.")
                with gr.Row():
                    m_preset = gr.Dropdown(
                        list(MODERN_PRESETS.keys()),
                        value="💃 AI Influencer: Alina Kapoor (Fashion & Lifestyle — 9:16)",
                        label="⚡ 1-Click Character / Channel Preset",
                        scale=2,
                    )
                    asp = gr.Dropdown(["9:16 Vertical (768x1344)", "16:9 Horizontal (1344x768)", "1:1 Square (1024x1024)"], value="9:16 Vertical (768x1344)", label="Aspect Ratio", scale=1)
                p_in = gr.Textbox(
                    label="Prompt (Auto-filled by Preset — edit bhi kar sakte hain)",
                    value=MODERN_PRESETS["💃 AI Influencer: Alina Kapoor (Fashion & Lifestyle — 9:16)"][0],
                    lines=2,
                )
                with gr.Accordion("⚙️ Fine-Tune Photo Settings (Steps, Seed & Negative Prompt)", open=False):
                    with gr.Row():
                        st = gr.Slider(15, 35, value=25, step=1, label="Sampling Steps")
                        seed_in = gr.Number(value=-1, label="Seed (-1 = Random)")
                    n_in = gr.Textbox(label="Custom Negative Prompt (Optional)", lines=2)
                btn_i = gr.Button("📸 Generate Crisp HD Photo", variant="primary")
                with gr.Row():
                    out_i = gr.Image(label="Output Image", type="filepath")
                    out_i_file = gr.File(label="Download Full-Res PNG")
                msg_i = gr.Textbox(label="Status", interactive=False)
                btn_i.click(generate_modern_image, [p_in, n_in, asp, st, seed_in], [out_i, out_i_file, msg_i])

            # TAB 2: WAN 2.1 VIDEO GENERATOR
            with gr.Tab("🎬 2. Wan 2.1 HD Video (1.3B Fast)"):
                gr.Markdown("💡 **Wan 2.1 (1.3B):** T4 GPU VAE Tiling + CRF-18 Sharp HD Upscale ke saath bina OOM crash ke smooth video banata hai.")
                vp_in = gr.Textbox(label="Video Motion Prompt", lines=3, placeholder="e.g. Young Indian woman smiling in sunlit cafe, gentle hair breeze, cinematic 35mm camera motion...")
                with gr.Row():
                    vasp = gr.Dropdown(["9:16 Vertical (720x1280 HD)", "16:9 Horizontal (1280x720 HD)"], value="9:16 Vertical (720x1280 HD)", label="Video Aspect Ratio")
                    vst = gr.Slider(15, 35, value=25, step=1, label="Quality Steps")
                with gr.Accordion("⚙️ Wan 2.1 Advanced Settings (Frame Count)", open=False):
                    vframes = gr.Slider(17, 49, value=33, step=4, label="Frame Count (33 = ~2s smooth clip, 49 = ~3s clip)")
                btn_v = gr.Button("🎬 Generate Wan 2.1 HD Video", variant="primary")
                out_v = gr.Video(label="Output HD Video")
                msg_v = gr.Textbox(label="Status", interactive=False)
                btn_v.click(generate_wan_video, [vp_in, vasp, vst, vframes], [out_v, msg_v])

            # TAB 3: NATURAL VOICEOVER
            with gr.Tab("🎙️ 3. Natural Voiceover (320k MP3)"):
                vt_in = gr.Textbox(label="Voiceover Script", lines=4, placeholder="Yahan apni Hindi, Hinglish ya English script likhein...")
                with gr.Row():
                    vv_in = gr.Dropdown(["hi-IN-SwaraNeural", "hi-IN-AnanyaNeural", "hi-IN-MadhurNeural", "en-IN-NeerjaNeural", "en-IN-PrabhatNeural"], value="hi-IN-SwaraNeural", label="Voice")
                with gr.Accordion("⚙️ Voice Speed & Pitch Fine-Tune", open=False):
                    with gr.Row():
                        vrate = gr.Textbox(label="Speed", value="-2%")
                        vpitch = gr.Textbox(label="Pitch", value="-1Hz")
                btn_a = gr.Button("🎙️ Generate Studio Voiceover", variant="primary")
                out_a = gr.Audio(label="Output Audio (Auto-Sent to Combiner Tab)", type="filepath")
                msg_a = gr.Textbox(label="Status", interactive=False)
                btn_a.click(generate_voice, [vt_in, vv_in, vrate, vpitch], [out_a, msg_a])

            # TAB 4: 1-CLICK QUICK REEL / VIDEO COMBINER
            with gr.Tab("🎞️ 4. 1-Click Quick Video Assembler (1080p MP4)"):
                gr.Markdown("💡 **Photo + Wan 2.1 Video + Voiceover ko 1-Click me Final 1080p MP4 banayein (Zero Face Stretch).**")
                with gr.Row():
                    cmb_imgs = gr.CheckboxGroup(choices=[f for f in list_hub_files("images") if f != "None"], label="Select Generated Images (03_images)")
                    cmb_vids = gr.CheckboxGroup(choices=[f for f in list_hub_files("raw_videos") if f != "None"], label="Select Wan 2.1 Videos (04_raw_videos)")
                with gr.Row():
                    cmb_asp = gr.Dropdown(["9:16 Vertical Reel (1080x1920)", "16:9 Horizontal YouTube (1920x1080)"], value="9:16 Vertical Reel (1080x1920)", label="Export Format")
                    cmb_kb = gr.Checkbox(value=True, label="Smooth Ken Burns Zoom on Photos")
                with gr.Accordion("⚙️ Background Music Fine-Tune", open=False):
                    with gr.Row():
                        cmb_bgm = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Optional Saved BGM")
                        cmb_vol = gr.Slider(0.05, 0.50, value=0.18, step=0.05, label="BGM Volume")
                cmb_btn = gr.Button("🚀 Render Final 1080p Video (MP4)", variant="primary")
                cmb_out = gr.Video(label="Final Exported Video")
                cmb_msg = gr.Textbox(label="Export Status", interactive=False)
                cmb_btn.click(quick_assemble_reel, [cmb_imgs, cmb_vids, out_a, cmb_bgm, cmb_vol, cmb_asp, cmb_kb], [cmb_out, cmb_msg])

        # Wire preset & Drive sync
        m_preset.change(apply_modern_preset, [m_preset], [p_in, asp, vv_in])
        colab_btn.click(drive_connect_colab_native, [], [colab_msg, banner, cmb_imgs, cmb_vids, vv_in, cmb_bgm])
        s2.click(drive_step2, code, [dmsg, banner, cmb_imgs, cmb_vids, vv_in, cmb_bgm])
        ref_btn.click(refresh_hub_assets, None, [banner, cmb_imgs, cmb_vids, vv_in, cmb_bgm])

    return demo

# ------------------------------------------------------------------ Smart Single-Fallback Tunnel (Same as Studios 00–05)
_ACTIVE_TUNNELS = []

def _show_new_tab_banner(url, label="Live Link"):
    print(f"\n====================================================", flush=True)
    print(f"🚀 STUDIO 06 LINK ({label}): {url}", flush=True)
    print(f"====================================================\n", flush=True)
    try:
        from IPython.display import display, HTML
        display(HTML(
            f'<div style="margin:12px 0;padding:16px;background:#111622;border:2px solid #f59e0b;border-radius:12px;font-family:sans-serif;">'
            f'<div style="color:#fbbf24;font-size:15px;font-weight:700;margin-bottom:6px;">🚀 AI Studio 06 Ready ({label}):</div>'
            f'<a href="{url}" target="_blank" rel="noopener" style="display:inline-block;padding:10px 18px;background:#f59e0b;color:#000000;font-weight:800;font-size:16px;border-radius:8px;text-decoration:none;">👉 Click Here to Open Studio 06</a>'
            f'<div style="margin-top:8px;color:#38bdf8;font-size:13px;word-break:break-all;">{url}</div>'
            f'</div>'
        ))
    except Exception:
        pass

def _read_proc_for_url(proc, pattern, timeout_sec=22):
    deadline = time.time() + timeout_sec
    buf = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        rlist, _, _ = select.select([proc.stdout], [], [], 0.3)
        if rlist:
            chunk = os.read(proc.stdout.fileno(), 4096).decode("utf-8", errors="ignore")
            if chunk:
                buf += chunk
                m = re.search(pattern, buf)
                if m:
                    return m.group(0)
    return None

def _start_single_fallback_tunnel(port=7860):
    try:
        cf_bin = shutil.which("cloudflared")
        if not cf_bin:
            cf_path = "/kaggle/working/cloudflared" if IS_KAGGLE else os.path.abspath("cloudflared")
            if not os.path.exists(cf_path) or os.path.getsize(cf_path) < 1000000:
                subprocess.run(["curl", "-sL", "-o", cf_path, "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], timeout=60, check=False)
            if os.path.exists(cf_path) and os.path.getsize(cf_path) > 1000000:
                os.chmod(cf_path, 0o755)
                cf_bin = cf_path
        if cf_bin:
            proc = subprocess.Popen([cf_bin, "tunnel", "--protocol", "http2", "--edge-ip-version", "4", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", timeout_sec=25)
            if url:
                _ACTIVE_TUNNELS.append(proc)
                _show_new_tab_banner(url, "Cloudflare Backup")
                return url
            proc.terminate()
    except Exception:
        pass

    try:
        proc = subprocess.Popen(["ssh", "-p", "443", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-R", f"0:127.0.0.1:{port}", "a.pinggy.io"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.a\.free\.pinggy\.link", timeout_sec=20)
        if url:
            _ACTIVE_TUNNELS.append(proc)
            _show_new_tab_banner(url, "Pinggy Backup")
            return url
        proc.terminate()
    except Exception:
        pass
    return None

def launch_studio06(share=True, debug=False, port=7860):
    import inspect
    demo = build_ui()
    lp = inspect.signature(demo.launch).parameters
    kw = {}
    if "theme" in lp: kw["theme"] = _studio_theme()
    if "css" in lp: kw["css"] = CSS
    res = None
    try:
        res = demo.launch(share=share, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **kw)
    except Exception:
        res = demo.launch(share=False, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **kw)

    share_url = getattr(demo, "share_url", None) or (res[2] if isinstance(res, tuple) and len(res) >= 3 else None)
    if share_url and str(share_url).startswith("http"):
        _show_new_tab_banner(share_url, "Gradio Live")
    else:
        _start_single_fallback_tunnel(port=port)
    return res

if __name__ == "__main__":
    launch_studio06(share=True, debug=False, port=7860)
