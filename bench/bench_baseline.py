import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "bench" / "assets"
REF_PHOTOS = ROOT / "bench" / "ref_masks" / "photos"
REF_VIDEO = ROOT / "bench" / "ref_masks" / "video"
RESULTS = ROOT / "bench" / "results" / "baseline_rembg.jsonl"
WEIGHTS = ROOT / "weights" / "isnet-general-use.onnx"

REF_PHOTOS.mkdir(parents=True, exist_ok=True)
REF_VIDEO.mkdir(parents=True, exist_ok=True)
RESULTS.parent.mkdir(parents=True, exist_ok=True)

PHOTOS = sorted(ASSETS.glob("0*.jpg"))
VIDEO = ASSETS / "clip_1080p_10s.mp4"

def get_hw():
    brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    osv = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    return f"{brand}, {mem // (1024**3)} GiB RAM, macOS {osv}"

def dir_size(path):
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total

def run_rembg_once(provider, save_refs=False, video_frames=30):
    from rembg.sessions.dis_general_use import DisSession
    sess_opts = ort.SessionOptions()
    t0 = time.perf_counter()
    session = DisSession("isnet-general-use", sess_opts, providers=[provider])
    first_img = Image.open(PHOTOS[0]).convert("RGB")
    first_mask = session.predict(first_img)[0]
    cold_start_ms = (time.perf_counter() - t0) * 1000.0

    # Measure 5 photos (steady state, after session load + warmup)
    photo_ms = {}
    for p in PHOTOS:
        im = Image.open(p).convert("RGB")
        ts = time.perf_counter()
        mask = session.predict(im)[0]
        dt = (time.perf_counter() - ts) * 1000.0
        photo_ms[p.name] = round(dt, 2)
        if save_refs:
            mask.save(REF_PHOTOS / (p.stem + ".png"))

    # Also measure single-photo via full rembg.remove (RGBA composite)
    # Video benchmark via ffmpeg rawvideo pipe (matches rmbg.blood architecture)
    w, h = 1920, 1080
    frame_bytes = w * h * 3
    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-v", "error",
        "-i", str(VIDEO),
        "-frames:v", str(video_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    processed = 0
    tv0 = time.perf_counter()
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
        im = Image.fromarray(arr, mode="RGB")
        mask = session.predict(im)[0]
        if save_refs and (processed % 10 == 0):
            mask.save(REF_VIDEO / f"frame_{processed:03d}.png")
        processed += 1
    proc.wait()
    vid_s = time.perf_counter() - tv0
    vid_fps = processed / vid_s if vid_s > 0 else 0.0

    vals = list(photo_ms.values())
    vals_sorted = sorted(vals)
    rec = {
        "tool": "python-rembg",
        "rembg_version": "2.0.99",
        "model": "isnet-general-use",
        "provider": provider,
        "hardware": get_hw(),
        "venv_size_bytes": dir_size(ROOT / "bench" / ".venv"),
        "model_size_bytes": WEIGHTS.stat().st_size,
        "cold_start_ms": round(cold_start_ms, 2),
        "single_image_ms_per_photo": photo_ms,
        "single_image_median_ms": vals_sorted[len(vals_sorted)//2],
        "single_image_mean_ms": round(sum(vals)/len(vals), 2),
        "video_frames_measured": processed,
        "video_total_s": round(vid_s, 3),
        "video_fps": round(vid_fps, 3),
    }
    return rec

if __name__ == "__main__":
    mode = sys.argv[1]
    provider = sys.argv[2]
    save_refs = (mode == "save")
    video_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    os.environ["U2NET_HOME"] = str(ROOT / "weights")
    rec = run_rembg_once(provider, save_refs=save_refs, video_frames=video_frames)
    print(json.dumps(rec))
