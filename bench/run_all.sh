#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BIN="./rmbg.blood"
MODEL="weights/isnet-general-use.fp16.rmbg"
OUT="bench/results/rmbg_blood.jsonl"
mkdir -p bench/results
: > "$OUT"

echo "=== Full per-frame bench (5 photos + 300 video frames) ==="
/usr/bin/time -l "$BIN" --model "$MODEL" --bench --bench-dir bench/assets --bench-video bench/assets/clip_1080p_10s.mp4 --video-frames 300 > /tmp/bench_full.out 2> /tmp/bench_full.time
cat /tmp/bench_full.out >> "$OUT"
echo "--- full summary ---"
tail -n 1 /tmp/bench_full.out
grep "maximum resident set size" /tmp/bench_full.time

echo "=== Delta-skip bench (5 photos + 300 video frames) ==="
/usr/bin/time -l "$BIN" --model "$MODEL" --bench --bench-dir bench/assets --bench-video bench/assets/clip_1080p_10s.mp4 --video-frames 300 --delta-skip > /tmp/bench_delta.out 2> /tmp/bench_delta.time
cat /tmp/bench_delta.out >> "$OUT"
echo "--- delta summary ---"
tail -n 1 /tmp/bench_delta.out
grep "maximum resident set size" /tmp/bench_delta.time

echo "=== Fresh cold-start CLI end-to-end (process spawn -> cutout PNG written) ==="
python3 - <<'PY'
import subprocess, time, json
t0 = time.perf_counter()
subprocess.run(["./rmbg.blood", "--model", "weights/isnet-general-use.fp16.rmbg", "--in", "bench/assets/02_product.jpg", "--out", "/tmp/cold_cut.png"], check=True, stdout=subprocess.DEVNULL)
dt = (time.perf_counter() - t0) * 1000.0
rec = {"kind": "cold_start_e2e_cli", "image": "02_product.jpg", "wall_ms": round(dt, 2)}
print(json.dumps(rec))
with open("bench/results/rmbg_blood.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
PY

echo "=== End-to-end video .mov output (alpha-preserving qtrle, --delta-skip) ==="
"$BIN" --model "$MODEL" --in bench/assets/clip_1080p_10s.mp4 --out /tmp/out_delta.mov --delta-skip --codec qtrle
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration -of default=noprint_wrappers=1 /tmp/out_delta.mov
ls -lh /tmp/out_delta.mov
echo "=== Binary size ==="
stat -f%z "$BIN"
