#!/bin/bash
# End-to-end checks for brmbg video output. Run from anywhere after tools/build.sh.
# BRMBG, MODEL and WORK override the binary, weights and scratch directory.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRMBG="${BRMBG:-$ROOT/brmbg}"
MODEL="${MODEL:-$ROOT/weights/isnet-general-use.fp16.rmbg}"
PHOTO="$ROOT/bench/assets/01_portrait_hair.jpg"
WORK="${WORK:-$ROOT/scratch/check_video}"
REAL_FFMPEG="$(command -v ffmpeg)"

for f in "$BRMBG" "$MODEL" "$PHOTO"; do
    [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }
done
rm -rf "$WORK"
mkdir -p "$WORK/fake_enc" "$WORK/fake_dec"
cd "$WORK" || exit 2

fails=0
pass() { echo "pass  $1"; }
fail() { echo "FAIL  $1${2:+: $2}"; fails=$((fails + 1)); }
check() { # name, command...
    local name="$1" out
    shift
    if out="$("$@" 2>&1)"; then pass "$name"; else fail "$name" "$(echo "$out" | tail -3 | tr '\n' ' ')"; fi
}

gen() { ffmpeg -y -v error "$@" || { echo "clip generation failed: $*" >&2; exit 2; }; }
run() { "$BRMBG" --model "$MODEL" --delta-skip "$@" >run.log 2>&1 || { cat run.log; return 1; }; }

cat > px.py <<'EOF'
import sys, array, math

def load(p):
    return open(p, "rb").read()

def die(msg):
    sys.exit(msg)

def same_len(a, b):
    if len(a) != len(b) or not a:
        die("size mismatch %d vs %d" % (len(a), len(b)))

mode = sys.argv[1]
if mode == "rgb":  # rgb24 reference, rgba output, max mean error
    ref, out = load(sys.argv[2]), load(sys.argv[3])
    same_len(ref, bytes(len(out) // 4 * 3))
    err = sum(abs(ref[i] - out[i // 3 * 4 + i % 3]) for i in range(len(ref))) / len(ref)
    print("mean rgb error %.2f" % err)
    if err > float(sys.argv[4]):
        die("mean rgb error %.2f > %s" % (err, sys.argv[4]))
elif mode == "alpha":  # lossless rgba, output rgba, max mean error
    ref, out = load(sys.argv[2])[3::4], load(sys.argv[3])[3::4]
    same_len(ref, out)
    if min(out) > 8 or max(out) < 247:
        die("alpha range %d..%d" % (min(out), max(out)))
    err = sum(abs(a - b) for a, b in zip(ref, out)) / len(ref)
    print("mean alpha error %.2f" % err)
    if err > float(sys.argv[4]):
        die("mean alpha error %.2f > %s" % (err, sys.argv[4]))
elif mode == "comp":  # lossless rgba, output rgb24, bg hex, max mean error
    ref, out, bg = load(sys.argv[2]), load(sys.argv[3]), bytes.fromhex(sys.argv[4])
    same_len(bytes(len(ref) // 4 * 3), out)
    total = 0.0
    bg_sum, bg_n = [0, 0, 0], 0
    for p in range(len(out) // 3):
        a = ref[p * 4 + 3] / 255.0
        for c in range(3):
            total += abs(out[p * 3 + c] - (ref[p * 4 + c] * a + bg[c] * (1 - a)))
        if a == 0:
            bg_n += 1
            for c in range(3):
                bg_sum[c] += out[p * 3 + c]
    err = total / len(out)
    if not bg_n:
        die("no background pixels")
    shift = max(abs(bg_sum[c] / bg_n - bg[c]) for c in range(3))
    print("mean error %.2f, background shift %.2f" % (err, shift))
    if err > float(sys.argv[5]) or shift > 2.5:
        die("mean error %.2f, background colour shift %.2f" % (err, shift))
elif mode == "onset_video":  # gray frames, size, fps, expected seconds
    d, size, fps, want = load(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    for i in range(len(d) // size):
        if sum(d[i * size:(i + 1) * size]) / size > 128:
            got = i / fps
            if abs(got - want) > 1.5 / fps:
                die("flash at %.3f s, expected %.3f" % (got, want))
            break
    else:
        die("no flash")
elif mode == "onset_audio":  # s16 mono 8 kHz, expected seconds
    d = array.array("h", load(sys.argv[2]))
    for i, v in enumerate(d):
        if abs(v) > 1000:
            got = i / 8000
            if abs(got - float(sys.argv[3])) > 0.05:
                die("tone at %.3f s, expected %s" % (got, sys.argv[3]))
            break
    else:
        die("no tone")
EOF
px() { python3 -I px.py "$@"; }

probe() { ffprobe -v error -select_streams "$2" -show_entries "$3" -of csv=p=0 "$1" | head -1 | sed 's/,$//'; }
codec_of() { probe "$1" "$2" stream=codec_name; }
expect() { [ "$1" = "$2" ] || { echo "got '$1', expected '$2'"; return 1; }; }
near() { awk -v a="$1" -v b="$2" -v t="$3" 'BEGIN { d = a - b; if (d < 0) d = -d; if (a == "" || d > t) { printf "got %s, expected %s\n", a, b; exit 1 } }'; }
duration() { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1"; }
streams() { ffprobe -v error -show_entries stream=codec_type -of csv=p=0 "$1" | tr -d ',' | tr '\n' ' '; }
amd5() { ffmpeg -v error -i "$1" -map 0:a -c copy -f md5 - ; }

EXACT="flags=bicubic+accurate_rnd+full_chroma_int"
first_frame() { # input, pix_fmt, output, decoder options...
    local in="$1" fmt="$2" out="$3"
    shift 3
    ffmpeg -y -v error "$@" -i "$in" -frames:v 1 -vf "scale=$EXACT,format=$fmt" -f rawvideo "$out"
}

# Clips
STILL=(-loop 1 -framerate 30 -i "$PHOTO")
X264=(-c:v libx264 -preset veryfast -crf 8 -pix_fmt yuv420p)
gen "${STILL[@]}" -f lavfi -i sine=frequency=440 -vf scale=320:-2 -t 1 "${X264[@]}" -c:a aac still.mp4
gen -i still.mp4 -an -c copy mute.mp4
gen -i still.mp4 -c:v copy -c:a pcm_s16le pcm.mov
printf '1\n00:00:00,000 --> 00:00:00,900\nhello\n' > s.srt
gen -i still.mp4 -i s.srt -map 0 -map 1 -c copy -c:s mov_text subs.mp4
for r in 90 180 270; do gen -display_rotation "$r" -i still.mp4 -c copy "rot$r.mp4"; done
gen "${STILL[@]}" -vf scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709 -frames:v 3 "${X264[@]}" hd.mp4
gen -i hd.mp4 -c copy -bsf:v h264_mp4toannexb,h264_metadata=colour_primaries=2:transfer_characteristics=2:matrix_coefficients=2 -f h264 hd_untagged.264
gen -f h264 -r 30 -i hd_untagged.264 -c copy hd_untagged.mp4
check "untagged clip really is untagged" expect "$(ffprobe -v error -select_streams v -show_entries stream=color_space -of csv=p=0 hd_untagged.mp4)" unknown
gen "${STILL[@]}" -vf scale=321:247 -frames:v 6 -c:v qtrle odd.mov
FLASH="color=black:s=160x120:r=30:d=3,drawbox=c=white:t=fill:enable='gte(t,2)'"
TONE="aevalsrc='if(gte(t,2),0.5*sin(2*PI*880*t),0)':s=48000:d=3"
gen -f lavfi -i "$FLASH,select='lt(t,1)*not(mod(n,5))+gte(t,1)'" -f lavfi -i "$TONE" -fps_mode vfr "${X264[@]}" -c:a aac vfr.mp4
gen -itsoffset 0.5 -f lavfi -i "color=black:s=160x120:r=30:d=2.5,drawbox=c=white:t=fill:enable='gte(t,1.5)'" \
    -f lavfi -i "$TONE" "${X264[@]}" -c:a aac late.mp4

# Lossless references
check "qtrle transparent run" run --in still.mp4 --out ref.mov --codec qtrle
check "alpha reference decodes" first_frame ref.mov rgba ref.rgba
first_frame still.mp4 rgb24 still.rgb
check "qtrle: rgb matches input" px rgb still.rgb ref.rgba 0.2

# Audio
check "mp4 -> mp4 run" run --in still.mp4 --out a.mp4 --bg '#20c040'
check "mp4: aac stream copied" expect "$(amd5 a.mp4)" "$(amd5 still.mp4)"
check "mp4: audio and video durations agree" near "$(probe a.mp4 a:0 stream=duration)" "$(probe a.mp4 v:0 stream=duration)" 0.05
check "mp4 -> webm run" run --in still.mp4 --out a.webm --bg '#20c040'
check "webm: transcoded to opus" expect "$(codec_of a.webm a:0)" opus
check "webm: duration" near "$(duration a.webm)" 1.0 0.08
check "pcm mov -> mp4 run" run --in pcm.mov --out pcm.mp4 --bg '#20c040'
check "mp4: pcm transcoded to aac" expect "$(codec_of pcm.mp4 a:0)" aac
check "pcm mov -> mov run" run --in pcm.mov --out pcm_out.mov
check "mov: pcm copied" expect "$(codec_of pcm_out.mov a:0)" pcm_s16le
check "silent input run" run --in mute.mp4 --out mute.mov
check "silent input: video only" expect "$(streams mute.mov)" "video "
check "--video-frames run" run --in still.mp4 --out cut.mov --video-frames 9
check "--video-frames: 9 frames" expect "$(probe cut.mov v:0 stream=nb_frames)" 9
check "--video-frames: audio trimmed" near "$(probe cut.mov a:0 stream=duration)" 0.3 0.05
check "subtitle input run" run --in subs.mp4 --out subs.mkv --bg '#20c040'
check "subtitle and data streams dropped" expect "$(streams subs.mkv)" "video audio "
check "avi run" run --in still.mp4 --out a.avi --bg '#20c040'
check "avi: h264 with ac3" expect "$(codec_of a.avi v:0) $(codec_of a.avi a:0)" "h264 ac3"

# Sync
sync_case() { # label, input, flash seconds, tone seconds
    check "$1 run" run --in "$2" --out sync.mov --codec qtrle
    ffmpeg -y -v error -i sync.mov -map 0:v -vf format=gray -f rawvideo sync.gray
    ffmpeg -y -v error -i sync.mov -map 0:a -ac 1 -ar 8000 -f s16le sync.pcm
    local fps
    fps="$(probe sync.mov v:0 stream=r_frame_rate | awk -F/ '{ print $1 / $2 }')"
    check "$1: picture on time" px onset_video sync.gray $((160 * 120)) "$fps" "$3"
    check "$1: sound on time" px onset_audio sync.pcm "$4"
}
sync_case "variable frame rate" vfr.mp4 2.0 2.0
sync_case "late video start" late.mp4 2.0 2.0

# Orientation
for r in 0 90 180 270; do
    in="rot$r.mp4"
    [ "$r" = 0 ] && in=still.mp4
    check "rotation $r run" run --in "$in" --out "o$r.mov" --codec qtrle
    want="320,246"
    { [ "$r" = 90 ] || [ "$r" = 270 ]; } && want="246,320"
    check "rotation $r: displayed size" expect "$(probe "o$r.mov" v:0 stream=width,height)" "$want"
    check "rotation $r: no rotation metadata" expect "$(probe "o$r.mov" v:0 stream_side_data=rotation)" ""
    first_frame "$in" rgb24 rot.rgb
    first_frame "o$r.mov" rgba rot.rgba
    check "rotation $r: pixels upright" px rgb rot.rgb rot.rgba 0.2
done

# Alpha and colour
alpha_case() { # output, expected codec, decoder options...
    local out="$1" codec="$2"
    shift 2
    check "$out run" run --in still.mp4 --out "$out"
    check "$out: codec" expect "$(codec_of "$out" v:0)" "$codec"
    first_frame "$out" rgba alpha.rgba "$@"
    check "$out: alpha survives decode" px alpha ref.rgba alpha.rgba 2.0
    check "$out: rgb matches input" px rgb still.rgb alpha.rgba 4.0
}
alpha_case t.mov prores
alpha_case t.webm vp9 -c:v libvpx-vp9
alpha_case t.mkv vp9 -c:v libvpx-vp9

opaque_case() { # output, input, reference rgba, decoder options...
    local out="$1" in="$2" ref="$3"
    shift 3
    check "$out run" run --in "$in" --out "$out" --bg '#20c040' "$@"
    first_frame "$out" rgb24 comp.rgb
    check "$out: colour matches lossless composite" px comp "$ref" comp.rgb 20c040 3.0
}
opaque_case c.mp4 still.mp4 ref.rgba
opaque_case c.webm still.mp4 ref.rgba
opaque_case c_prores.mov still.mp4 ref.rgba --codec prores
check "sd output tagged smpte170m tv" expect "$(probe c.mp4 v:0 stream=color_range,color_space)" "tv,smpte170m"

check "hd reference run" run --in hd.mp4 --out hdref.mov --codec qtrle
first_frame hdref.mov rgba hd.rgba
first_frame hd.mp4 rgb24 hd.rgb
check "hd: decoded with bt709" px rgb hd.rgb hd.rgba 0.2
opaque_case hd_c.mp4 hd.mp4 hd.rgba
check "hd output tagged bt709 tv" expect "$(probe hd_c.mp4 v:0 stream=color_range,color_space,color_transfer,color_primaries)" "tv,bt709,bt709,bt709"
check "untagged hd run" run --in hd_untagged.mp4 --out hdu.mov --codec qtrle
first_frame hdu.mov rgba hdu.rgba
check "untagged hd: read as bt709" px rgb hd.rgb hdu.rgba 0.2

check "odd size h264 run" run --in odd.mov --out odd.mp4 --bg '#20c040'
check "odd size h264: padded to even" expect "$(probe odd.mp4 v:0 stream=width,height)" "322,248"

# Combinations that cannot work fail before the engine loads (the model path does not exist).
refuse() { # name, expected message, args...
    local name="$1" msg="$2" out code
    shift 2
    out="$("$BRMBG" --model /nonexistent.rmbg --in still.mp4 "$@" 2>&1)"
    code=$?
    if [ "$code" != 0 ] && [[ "$out" == *"$msg"* ]]; then pass "$name"; else fail "$name" "code=$code $out"; fi
}
refuse "alpha in mp4 refused" "cannot carry transparency" --out x.mp4
refuse "alpha in avi refused" "cannot carry transparency" --out x.avi
refuse "h264 transparent refused" "h264 has no alpha" --out x.mov --codec h264
refuse "prores in webm refused" ".webm cannot hold prores" --out x.webm --codec prores
refuse "qtrle in mp4 refused" ".mp4 cannot hold qtrle" --out x.mp4 --codec qtrle --bg '#000000'
refuse "vp9 in mov refused" ".mov cannot hold vp9" --out x.mov --codec vp9
refuse "unknown extension refused" "unsupported video output" --out x.gif
refuse "output over input refused" "overwrite an input" --out still.mp4 --bg '#000000'
refuse "output over input refused, other spelling" "overwrite an input" --out ./still.mp4 --bg '#000000'
ln -s still.mp4 link.mp4
refuse "output linking to the input refused" "overwrite an input" --out link.mp4 --bg '#000000'
cp "$PHOTO" bg.jpg && ln -s bg.jpg bg.mp4
refuse "output linking to the --bg image refused" "overwrite an input" --out bg.mp4 --bg bg.jpg
mkdir masks && ffmpeg -v error -i bg.jpg -frames:v 1 masks/frame_000002.png
refuse "mask over the --bg image refused" "overwrite an input" --out x.mov --bg masks/frame_000002.png --raw-alpha-dir masks
refuse "unreadable --bg image refused" "failed to read background" --out x.mov --bg none.png
refuse "NaN threshold refused" "--motion-thresh must be" --out x.mov --motion-thresh nan
refuse "negative threshold refused" "--edge-thresh must be" --out x.mov --edge-thresh -1
refuse "--smooth with a zero cut threshold refused" "--smooth needs" --out x.mov --smooth --cut-thresh 0
refuse "unknown codec refused" "invalid --codec" --out x.mov --codec av1

# Failures: nonzero exit and ffmpeg's own message.
broken() { # name, expected stderr fragment, args...
    local name="$1" msg="$2" out code
    shift 2
    out="$("$BRMBG" --model "$MODEL" --delta-skip "$@" 2>&1)"
    code=$?
    if [ "$code" != 0 ] && [[ "$out" == *"$msg"* ]]; then pass "$name"; else fail "$name" "code=$code $(echo "$out" | tail -3 | tr '\n' ' ')"; fi
}
for name in -dash.mp4 a_12:00.mp4 clip.m4v; do
    cp ./still.mp4 "./$name"
    check "input named $name" run --in "$name" --out "./named.mp4" --bg '#000000' --video-frames 3
done
check "output named -o_12:00.mp4" run --in still.mp4 --out -o_12:00.mp4 --bg '#000000' --video-frames 3
check "output with that name exists" test -s ./-o_12:00.mp4
broken "a URL is a missing file, not a download" "No such file or directory" --in http://127.0.0.1:9/still.mp4 --out url.mov
half() { head -c $(($(wc -c < "$1") / 2)) "$1" > "$2"; }
gen -i still.mp4 -c copy -movflags +faststart fast.mp4
gen -i still.mp4 -c copy full.mkv
half fast.mp4 trunc.mp4
half full.mkv trunc.mkv
broken "truncated mp4 input fails" "partial file" --in trunc.mp4 --out bad1.mov
broken "truncated mkv input fails" "File ended prematurely" --in trunc.mkv --out bad2.mov

cat > fake_enc/ffmpeg <<EOF
#!/bin/bash
case " \$* " in *" -pix_fmt rgba "*) cat >/dev/null; echo "fake encoder: trailer write failed" >&2; exit 3 ;; esac
exec "$REAL_FFMPEG" "\$@"
EOF
cat > fake_dec/ffmpeg <<EOF
#!/bin/bash
case " \$* " in *" -xerror "*) "$REAL_FFMPEG" "\$@" | head -c $((320 * 246 * 3 * 5)); echo "fake decoder: died midway" >&2; exit 7 ;; esac
exec "$REAL_FFMPEG" "\$@"
EOF
chmod +x fake_enc/ffmpeg fake_dec/ffmpeg
PATH="$WORK/fake_enc:$PATH" broken "encoder failure at the end fails" "fake encoder: trailer write failed" --in still.mp4 --out bad3.mov
PATH="$WORK/fake_dec:$PATH" broken "decoder failure midway fails" "fake decoder: died midway" --in still.mp4 --out bad4.mov
if [ -e /dev/full ]; then # Linux only
    ln -s /dev/full full.mov
    broken "full disk fails with ffmpeg's error" "No space left" --in still.mp4 --out full.mov
fi
broken "unwritable output fails with ffmpeg's error" "No such file or directory" --in still.mp4 --out missing/dir/out.mov

# Decontamination on full and delta-skipped frames: alpha and solid pixels as without it.
cat > soft.py <<'EOF'
import sys
a, b = open(sys.argv[1], 'rb').read(), open(sys.argv[2], 'rb').read()
assert a and len(a) == len(b), 'size mismatch'
assert a[3::4] == b[3::4], 'alpha changed'
changed = 0
for i in range(0, len(a), 4):
    if a[i:i + 3] != b[i:i + 3]:
        assert 0 < a[i + 3] < 255, 'colour changed at alpha %d' % a[i + 3]
        changed += 1
print('soft pixels changed:', changed)
assert changed > 0
EOF
decon() { # extra video options
    local v
    for v in off on; do
        "$BRMBG" --model "$MODEL" --in still.mp4 --out dc_$v.mov --codec qtrle --video-frames 6 "$@" \
            $([ $v = on ] && echo --decontaminate) >run.log 2>&1 || { cat run.log; return 1; }
        ffmpeg -y -v error -i dc_$v.mov -f rawvideo -pix_fmt rgba dc_$v.raw || return 1
    done
    python3 soft.py dc_off.raw dc_on.raw
}
for v in "" "--delta-skip" "--smooth" "--delta-skip --smooth"; do
    check "decontaminate: video ${v:-full frames}" decon $v
done

cd "$ROOT" || exit 2
if [ "$fails" = 0 ]; then
    rm -rf "$WORK"
    echo "all video checks passed"
else
    echo "$fails video checks failed (outputs kept in $WORK)"
    exit 1
fi
