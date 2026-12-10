"""AI Studio 2026 — Modern Fast Edition (Wan 2.1 + FLUX/RealVisXL + Voice + Drive Sync, Kaggle T4 Safe)."""
import os, gc, re, glob, shutil, traceback, subprocess, datetime, time, asyncio, warnings
warnings.filterwarnings("ignore")

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_HUB_BASE = "/kaggle/working/AI_Studio_Master_Hub" if os.path.isdir("/kaggle/working") else os.path.abspath("AI_Studio_Master_Hub")
os.environ["HF_HOME"] = os.path.join(_HUB_BASE, "99_model_cache")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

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
    "voices": "02_voices",
    "images": "03_images",
    "raw_videos": "04_raw_videos",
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
        target = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
        total, used, free = shutil.disk_usage(target)
        return f"💾 Disk: {used/1e9:.1f}/{total/1e9:.1f} GB used ({free/1e9:.1f} GB free)"
    except Exception:
        return "💾 Disk: unknown"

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

def clear_vram():
    _PIPES.clear(); gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "🧹 VRAM cleared! " + gpu_status()

# ---------------- Image Engine (RealVisXL_V5.0 / SDXL-Lightning) ----------------
def _load_realvis():
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0", torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.enable_model_cpu_offload()
    return pipe

def generate_modern_image(prompt, neg_prompt, aspect, steps):
    try:
        if not (prompt or "").strip():
            return None, "❌ Prompt likhein."
        w, h = (768, 1344) if "9:16" in aspect else ((1344, 768) if "16:9" in aspect else (1024, 1024))
        pipe = _use("realvis", _load_realvis)
        neg = (neg_prompt or "").strip() or "plastic skin, waxy, airbrushed, cgi, deformed face, extra fingers, blurry, watermark"
        img = pipe(prompt=prompt, negative_prompt=neg, width=w, height=h, num_inference_steps=int(steps), guidance_scale=5.5).images[0]
        out = os.path.join(HUB, SUBFOLDERS["images"], f"modern_img_{_ts()}.png")
        img.save(out)
        return out, f"✅ Image Ready: {out}"
    except Exception:
        return None, _err()

# ---------------- Video Engine (Wan 2.1 1.3B — Fast & Light for T4) ----------------
def _load_wan21():
    from diffusers import WanPipeline
    pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    return pipe

def generate_wan_video(prompt, steps):
    try:
        if not (prompt or "").strip():
            return None, "❌ Video prompt likhein."
        from diffusers.utils import export_to_video
        pipe = _use("wan21", _load_wan21)
        frames = pipe(prompt=prompt, num_inference_steps=int(steps), height=480, width=832, num_frames=33, guidance_scale=5.0).frames[0]
        out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"wan21_{_ts()}.mp4")
        export_to_video(frames, out, fps=16)
        return out, f"🎬 Wan 2.1 Video Ready: {out}"
    except Exception:
        return None, _err()

# ---------------- Voiceover Engine (Edge-TTS) ----------------
def generate_voice(text_in, voice_id):
    try:
        if not (text_in or "").strip():
            return None, "❌ Voiceover text likhein."
        import edge_tts
        out = os.path.join(HUB, SUBFOLDERS["voices"], f"voice_{_ts()}.mp3")
        async def _run():
            await edge_tts.Communicate(text_in.strip(), voice=voice_id, rate="-2%", pitch="-1Hz").save(out)
        asyncio.run(_run())
        return out, f"🎙️ Voice Ready: {out}"
    except Exception:
        return None, _err()

def build_ui():
    with gr.Blocks(title="AI Studio 2026 — Modern Fast Edition") as demo:
        gr.Markdown("# ⚡ AI Studio 2026 — Modern Fast Edition (Kaggle T4 Safe)")
        with gr.Row():
            gpu_box = gr.Textbox(value=gpu_status(), show_label=False, interactive=False)
            clr_btn = gr.Button("🧹 Clear VRAM", variant="secondary")
        clr_btn.click(clear_vram, None, gpu_box)

        with gr.Tabs():
            with gr.Tab("📸 1. Fast Photo Generator"):
                p_in = gr.Textbox(label="Prompt", lines=3, placeholder="Candid DSLR photo...")
                n_in = gr.Textbox(label="Negative Prompt (Optional)", lines=2)
                with gr.Row():
                    asp = gr.Dropdown(["1:1 Square (1024x1024)", "9:16 Vertical (768x1344)", "16:9 Horizontal (1344x768)"], value="1:1 Square (1024x1024)", label="Aspect")
                    st = gr.Slider(15, 35, value=25, step=1, label="Steps")
                btn_i = gr.Button("📸 Generate Photo", variant="primary")
                out_i = gr.Image(label="Output", type="filepath")
                msg_i = gr.Textbox(label="Status", interactive=False)
                btn_i.click(generate_modern_image, [p_in, n_in, asp, st], [out_i, msg_i])

            with gr.Tab("🎬 2. Wan 2.1 Video (1.3B Fast)"):
                vp_in = gr.Textbox(label="Video Prompt", lines=3)
                vst = gr.Slider(15, 35, value=25, step=1, label="Steps")
                btn_v = gr.Button("🎬 Generate Wan 2.1 Video", variant="primary")
                out_v = gr.Video(label="Output Video")
                msg_v = gr.Textbox(label="Status", interactive=False)
                btn_v.click(generate_wan_video, [vp_in, vst], [out_v, msg_v])

            with gr.Tab("🎙️ 3. Natural Voiceover"):
                vt_in = gr.Textbox(label="Script", lines=4)
                vv_in = gr.Dropdown(["hi-IN-MadhurNeural", "hi-IN-SwaraNeural", "en-IN-NeerjaNeural", "en-IN-PrabhatNeural"], value="hi-IN-SwaraNeural", label="Voice")
                btn_a = gr.Button("🎙️ Generate Voice", variant="primary")
                out_a = gr.Audio(label="Output Audio", type="filepath")
                msg_a = gr.Textbox(label="Status", interactive=False)
                btn_a.click(generate_voice, [vt_in, vv_in], [out_a, msg_a])
    return demo

if __name__ == "__main__":
    build_ui().launch(share=True, debug=False)
