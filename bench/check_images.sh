#!/bin/bash
# End-to-end checks of photo and batch modes against the built binary.
# Needs ./brmbg, the weights, bench/assets/02_product.jpg, ImageMagick and python3.
# Overrides: BRMBG=path MODEL=path PHOTO=path
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$(realpath "${BRMBG:-$root/brmbg}")"
MODEL="$(realpath "${MODEL:-$root/weights/isnet-general-use.fp16.rmbg}")"
PHOTO="$(realpath "${PHOTO:-$root/bench/assets/02_product.jpg}")"
for f in "$BIN" "$MODEL" "$PHOTO"; do
    [ -f "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
mkdir -p "$root/scratch"
work="$(mktemp -d "$root/scratch/check.XXXXXX")"
trap 'rm -rf "$work"' EXIT
cd "$work" || exit 2

failures=0
check() {
    local name="$1"; shift
    if "$@" >check.log 2>&1; then
        echo "pass  $name"
    else
        echo "FAIL  $name"
        sed 's/^/      /' check.log | tail -5
        failures=$((failures + 1))
    fi
}

run() { "$BIN" --model "$MODEL" "$@"; }
dims() { magick identify -format '%wx%h' "$1"; }
pixel() { magick "$1" -format "%[hex:p{$2,$3}]" info:; }
raw() { magick "$1" -depth 8 rgba:- | sha256sum; }
rmse() { magick compare -metric RMSE "$1" "$2" null: 2>&1 | sed 's/.*(\(.*\))/\1/'; }
close() { [ "$(dims "$1")" = "$(dims "$2")" ] && awk -v v="$(rmse "$1" "$2")" 'BEGIN { exit !(v < 0.03) }'; }
magic() { head -c 12 "$1" | od -An -c | tr -d ' \n'; }
is_png() { [[ "$(magic "$1")" == 211PNG* ]]; }
is_webp() { [[ "$(magic "$1")" == RIFF*WEBP ]]; }
fails_with() {
    local want="$1"; shift
    local err status
    err="$("$@" 2>&1 >/dev/null)"; status=$?
    echo "status=$status $err"
    [ "$status" = 1 ] && [[ "$err" == *"$want"* ]]
}

# tag.py SRC DST ORIENTATION: add an EXIF orientation to a JPEG, PNG or WebP.
cat > tag.py <<'PY'
import struct, sys, zlib
src, dst, o = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = open(src, 'rb').read()
tiff = b'MM\x00*' + struct.pack('>IHHHIHHI', 8, 1, 0x112, 3, 1, o, 0, 0)
if data[:2] == b'\xff\xd8':
    body = b'Exif\x00\x00' + tiff
    data = data[:2] + b'\xff\xe1' + struct.pack('>H', len(body) + 2) + body + data[2:]
elif data[:4] == b'\x89PNG':
    chunk = struct.pack('>I', len(tiff)) + b'eXIf' + tiff + struct.pack('>I', zlib.crc32(b'eXIf' + tiff))
    data = data[:33] + chunk + data[33:]
else:
    rest = data[12:] + b'EXIF' + struct.pack('<I', len(tiff)) + tiff
    data = b'RIFF' + struct.pack('<I', len(rest) + 4) + b'WEBP' + rest
open(dst, 'wb').write(data)
PY

magick "$PHOTO" -resize 500x -strip -quality 95 -sampling-factor 4:4:4 up.jpg
size="$(dims up.jpg)"
check "single image to PNG" run --in up.jpg --out up.png
is_png up.png || { echo "FAIL  cannot continue without a cutout"; exit 1; }

# Batch naming and safety.
mkdir in
cp up.jpg in/a.jpg
magick up.jpg -flop in/a.png
cp up.jpg in/b.jpg
collide() {
    run --in in --out out --raw-alpha-dir masks || return 1
    [ "$(ls out | tr '\n' ' ')" = "a_jpg.png a_png.png b.png " ] || return 1
    [ "$(ls masks | tr '\n' ' ')" = "a_jpg.png a_png.png b.png " ] || return 1
    [ "$(raw out/a_jpg.png)" != "$(raw out/a_png.png)" ]
}
check "batch: colliding stems get distinct outputs and masks" collide
mkdir same_dir
cp up.jpg same_dir/c.jpg
cp up.png same_dir/d.png
sums() { sha256sum -- in/* same_dir/*; }
before="$(sums)"
same_dir() { fails_with "overwrite an input" run --in same_dir --out ./same_dir && [ ! -e same_dir/c.png ]; }
check "batch: --in equal to --out is refused before writing" same_dir
check "batch: --raw-alpha-dir over inputs is refused" fails_with "overwrite an input" run --in same_dir --out out2 --raw-alpha-dir same_dir
check "batch: --out and --raw-alpha-dir must differ" fails_with "same directory" run --in in --out same --raw-alpha-dir ./same
check "single: --in equal to --out is refused" fails_with "overwrite an input" run --in in/a.png --out ./in/a.png
ln -s in/a.png link.png
check "single: --out linking to the input is refused" fails_with "overwrite an input" run --in in/a.png --out link.png
check "single: --raw-alpha naming --out another way is refused" fails_with "same file" run --in up.jpg --out two.png --raw-alpha "$work/two.png"
check "inputs unchanged after refusals" test "$before" = "$(sums)"

mkdir broken
cp up.jpg broken/a.jpg
head -c 300 /dev/urandom > broken/b.jpg
cp up.jpg broken/c.jpg
keeps_going() {
    run --in broken --out broken_out >stdout.txt 2>stderr.txt
    [ $? = 1 ] || return 1
    [ -f broken_out/a.png ] && [ -f broken_out/c.png ] && [ ! -e broken_out/b.png ] || return 1
    grep -q 'b.jpg' stderr.txt && grep -q '2 succeeded, 1 failed' stdout.txt
}
check "batch: a corrupt file does not stop the rest" keeps_going

# EXIF orientation. Each stored image is the inverse of what its tag asks a viewer to do.
declare -A inverse=([1]="" [2]="-flop" [3]="-rotate 180" [4]="-flip" [5]="-transpose"
                    [6]="-rotate 270" [7]="-transverse" [8]="-rotate 90")
mkdir exif
for o in 1 2 3 4 5 6 7 8; do
    # shellcheck disable=SC2086
    magick up.jpg ${inverse[$o]} +repage -quality 95 -sampling-factor 4:4:4 stored.jpg
    python3 -I tag.py stored.jpg "exif/o$o.jpg" "$o"
done
check "exif: batch over 8 orientations" run --in exif --out exif_out
for o in 1 2 3 4 5 6 7 8; do
    check "exif: JPEG orientation $o comes out upright" close "exif_out/o$o.png" up.png
done
for kind in png webp; do
    magick up.jpg -rotate 270 +repage -define webp:lossless=true "stored.$kind"
    python3 -I tag.py "stored.$kind" "tagged.$kind" 6
    exif_kind() { run --in "tagged.$kind" --out "tagged_$kind.png" && close "tagged_$kind.png" up.png; }
    check "exif: $kind orientation 6 comes out upright" exif_kind
done
exif_bg() {
    run --in up.jpg --bg up.jpg --out bg_up.png && run --in up.jpg --bg exif/o6.jpg --out bg_o6.png && close bg_up.png bg_o6.png
}
check "exif: --bg image is oriented too" exif_bg
exif_bench() {
    mkdir -p bdir && cp exif/o6.jpg bdir/ && run --bench --bench-dir bdir >bench.txt && grep -q "\"w\":${size%x*},\"h\":${size#*x}" bench.txt
}
check "exif: bench mode sees the upright size" exif_bench

# WebP.
webp_lossless() { run --in up.jpg --out up.webp && is_webp up.webp && [ "$(raw up.webp)" = "$(raw up.png)" ]; }
check "webp: output is lossless against PNG" webp_lossless
webp_in() { run --in up.webp --out from_webp.png && is_png from_webp.png && [ "$(dims from_webp.png)" = "$size" ]; }
check "webp: input" webp_in
webp_batch() { run --in broken_out --out wb --format webp && is_webp wb/a.webp && is_webp wb/c.webp; }
check "webp: batch --format" webp_batch
magick -size 16385x8 xc:gray wide.png
check "webp: over 16384 px is a clear error" fails_with "too large for WebP" run --in wide.png --out wide.webp
check "webp: --format contradicting --out is refused" fails_with "contradicts" run --in up.jpg --out x.png --format webp

# Product options.
trimmed() {
    run --in up.jpg --trim --out trim.png || return 1
    local box
    box="$(magick trim.png -alpha extract -threshold 3.2% -format '%@' info:)"
    echo "size=$(dims trim.png) box=$box"
    [ "$(dims trim.png)" != "$size" ] && [ "$box" = "$(dims trim.png)+0+0" ]
}
check "product: --trim is tight around the subject" trimmed
tw="$(magick identify -format '%w' trim.png 2>/dev/null)"; th="$(magick identify -format '%h' trim.png 2>/dev/null)"
padded() { run --in up.jpg --trim --pad 10 --out pad.png && [ "$(dims pad.png)" = "$((tw + 20))x$((th + 20))" ] && [[ "$(pixel pad.png 0 0)" == *00 ]]; }
check "product: --pad adds a margin" padded
solid() { run --in up.jpg --canvas 400x400 --pad 8% --bg '#123456' --out solid.png && [ "$(dims solid.png)" = 400x400 ] && [[ "$(pixel solid.png 0 0)" == 123456* ]] && [[ "$(pixel solid.png 399 399)" == 123456* ]]; }
check "product: solid --bg fills canvas and padding" solid
canvas() { run --in up.jpg --canvas 1200x900 --out canvas.png && [ "$(dims canvas.png)" = 1200x900 ] && [[ "$(pixel canvas.png 0 0)" == *00 ]]; }
check "product: --canvas is exact and upscales" canvas
soft_pixels() { magick "$1" -alpha extract -threshold 1% -format '%[fx:mean]' info:; }
shadow() {
    run --in up.jpg --canvas 400x400 --pad 40 --out ns.png && run --in up.jpg --canvas 400x400 --pad 40 --shadow --out sh.png || return 1
    awk -v a="$(soft_pixels ns.png)" -v b="$(soft_pixels sh.png)" 'BEGIN { exit !(b > a * 1.02) }'
}
check "product: --shadow on transparent output" shadow
shadow_white() {
    run --in up.jpg --trim --shadow --shadow-opacity 0.6 --bg '#ffffff' --out shw.png && [[ "$(pixel shw.png 0 0)" == FFFFFF* ]]
}
check "product: --shadow on a solid background" shadow_white
bg_image() {
    magick -size 300x100 xc:'#00ff00' green.png
    run --in up.jpg --canvas 256x256 --pad 16 --bg green.png --out img.png && [ "$(dims img.png)" = 256x256 ] && [[ "$(pixel img.png 0 0)" == 00FF00* ]]
}
check "product: image --bg covers the canvas" bg_image
blur_trim() { run --in up.jpg --trim --bg blur:8 --out blur.png && [ "$(dims blur.png)" = "${tw}x$th" ]; }
check "product: --bg blur with --trim crops" blur_trim
check "product: --bg blur with --pad is refused" fails_with "keeps the source frame" run --in up.jpg --bg blur:8 --pad 4 --out x.png
check "product: --canvas with no room is refused" fails_with "no room" run --in up.jpg --canvas 100x100 --pad 60 --out x.png
magick -size 320x240 xc:white white.png
empty() { run --in white.png --trim --canvas 200x200 --shadow --out empty.png && [ "$(dims empty.png)" = 200x200 ]; }
check "product: blank input does not crash" empty
product_batch() { run --in broken_out --out pb --canvas 300x300 --bg '#ffffff' && [ "$(dims pb/a.png)" = 300x300 ] && [ "$(dims pb/c.png)" = 300x300 ]; }
check "product: batch" product_batch
magick -size 64x64 xc:red frame.png
ffmpeg -loglevel error -y -loop 1 -i frame.png -frames:v 2 -pix_fmt yuv420p clip.mp4
check "video rejects product options" fails_with "not video" run --in clip.mp4 --out v.mov --trim
check "video rejects --out -" fails_with "not video" run --in clip.mp4 --out -

# JPEG.
is_jpg() { [[ "$(head -c 3 "$1" | od -An -tx1 | tr -d ' \n')" == ffd8ff ]]; }
below() { awk -v v="$(rmse "$1" "$2")" -v m="$3" 'BEGIN { print "rmse=" v; exit !(v < m) }'; }
white() { run --in up.jpg --bg '#ffffff' "$@"; }
jpeg_matches() {
    white --out w.png && white --out w.jpg && is_jpg w.jpg && [ "$(dims w.jpg)" = "$size" ] && below w.jpg w.png 0.01
}
check "jpeg: output decodes close to the PNG of the same run" jpeg_matches
jpeg_probe() {
    [ "$(ffprobe -v error -select_streams v -show_entries stream=codec_name,pix_fmt,width,height -of csv=p=0 w.jpg)" = "mjpeg,${size%x*},${size#*x},yuvj444p" ] &&
        ffmpeg -v error -i w.jpg -f null -
}
check "jpeg: ffprobe reads it as 4:4:4" jpeg_probe
jpeg_names() { white --out W2.JPEG && cmp w.jpg W2.JPEG && white --out w3.jpg --format jpeg && cmp w.jpg w3.jpg; }
check "jpeg: .JPEG and --format jpeg" jpeg_names
jpeg_pipe() { white --out - --format jpg <up.jpg >pipe.jpg && cmp pipe.jpg w.jpg; }
check "jpeg: --format jpg to stdout" jpeg_pipe
jpeg_quality() {
    white --out q50.jpg --quality 50 && white --out q92.jpg --quality 92 && cmp q92.jpg w.jpg &&
        [ "$(stat -c %s q50.jpg 2>/dev/null || stat -f %z q50.jpg)" -lt "$(stat -c %s w.jpg 2>/dev/null || stat -f %z w.jpg)" ]
}
check "jpeg: --quality, default 92" jpeg_quality
# Soft edges: the composite must be straight alpha over the background, then survive JPEG.
soft_edges() {
    run --in up.jpg --out cut.png && run --in up.jpg --bg '#0040ff' --out blue.png && run --in up.jpg --bg '#0040ff' --out blue.jpg || return 1
    magick -size "$size" xc:'#0040ff' cut.png -compose over -composite -depth 8 over.png
    below over.png blue.png 0.004 && below blue.jpg blue.png 0.012
}
check "jpeg: soft edges are blended straight over --bg" soft_edges
jpeg_product() { run --in up.jpg --canvas 400x400 --pad 40 --shadow --bg '#ffffff' --out p.png && run --in up.jpg --canvas 400x400 --pad 40 --shadow --bg '#ffffff' --out p.jpg && below p.jpg p.png 0.01; }
check "jpeg: product canvas with shadow" jpeg_product
jpeg_batch() {
    run --in in --out jb --format jpg --bg '#ffffff' --raw-alpha-dir jm || return 1
    [ "$(ls jb | tr '\n' ' ')" = "a_jpg.jpg a_png.jpg b.jpg " ] && [ "$(ls jm | tr '\n' ' ')" = "a_jpg.png a_png.png b.png " ] && is_jpg jb/b.jpg
}
check "jpeg: batch names and collisions" jpeg_batch
jpeg_over_input() { fails_with "overwrite an input" run --in same_dir --out same_dir --format jpg --bg '#ffffff' && [ "$before" = "$(sums)" ]; }
check "jpeg: batch over its own inputs is refused" jpeg_over_input
# A missing model proves the refusal happens before any work.
early() { fails_with "add --bg" "$BIN" --model "$work/none.rmbg" "$@"; }
check "jpeg: transparent --out is refused up front" early --in up.jpg --out t.jpg
jpeg_batch_transparent() {
    early --in in --out jt --format jpg && [ "$(grep -c 'brmbg error' check.log)" = 1 ] && [ ! -e jt ] && [ ! -e t.jpg ]
}
check "jpeg: transparent batch is one error and writes nothing" jpeg_batch_transparent
check "jpeg: --format contradicting --out" fails_with "contradicts" white --out x.png --format jpg
check "jpeg: --quality without JPEG" fails_with "JPEG output only" white --out x.png --quality 80
check "jpeg: --quality out of range" fails_with "1..=100" white --out x.jpg --quality 101
check "jpeg: --raw-alpha .jpg is refused" fails_with "lossless mask" run --in up.jpg --out x.png --raw-alpha m.jpg
for ext in bmp tiff; do
    unknown_ext() { fails_with "unknown extension" white --out "x.$ext" && [ ! -e "x.$ext" ]; }
    check "output: .$ext is refused" unknown_ext
done
no_ext() { run --in up.jpg --out plain && cmp plain up.png; }
check "output: no extension is PNG" no_ext
jpeg_limit() {
    magick -size 65536x8 xc:gray long.png
    fails_with "too large for JPEG" run --in long.png --out long.jpg --bg '#ffffff' && [ ! -e long.jpg ]
}
check "jpeg: over 65535 px is a clear error" jpeg_limit
check "video rejects --quality" fails_with "not video" run --in clip.mp4 --out v.mov --quality 90
check "bench rejects --quality" fails_with "--bench does not take" run --bench --quality 90

# Decontamination only recolors soft pixels, and works on every background.
cat > soft.py <<'PY'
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
PY
decon() {
    run --in up.jpg --decontaminate --out dc.png || return 1
    magick up.png -depth 8 rgba:plain.raw && magick dc.png -depth 8 rgba:dc.raw && python3 soft.py plain.raw dc.raw
}
check "decontaminate: alpha and solid pixels unchanged" decon
decon_bg() {
    run --in up.jpg --bg "$1" --out bg0.png && run --in up.jpg --bg "$1" --decontaminate --out bg1.png || return 1
    [ "$(dims bg1.png)" = "$size" ] && [ "$(raw bg0.png)" != "$(raw bg1.png)" ]
}
magick -size 300x100 xc:'#2040c0' dcbg.png
for bg in '#e0208a' blur:8 dcbg.png; do
    check "decontaminate: --bg $bg" decon_bg "$bg"
done
check "decontaminate: with --feather" run --in up.jpg --feather 3 --decontaminate --out dcf.png

# Pipes.
piped() {
    run --in - --out - <up.jpg >pipe.png 2>pipe.err && cmp pipe.png up.png && grep -q ' -> - ' pipe.err
}
check "pipe: stdin to stdout is byte-identical, status on stderr" piped
piped_webp() { run --in - --out - --format webp --stats <up.jpg >pipe.webp 2>pipe.err && cmp pipe.webp up.webp && grep -q '^stats' pipe.err; }
check "pipe: --format webp" piped_webp
check "pipe: batch refuses --out -" fails_with "directory of inputs" run --in in --out -
check "no room for percent padding after rounding" fails_with "leaves no room" run --in up.jpg --canvas 50x50 --pad 49% --out x.png
check "feather over the limit" fails_with "0..=256" run --in up.jpg --feather 4294967296 --out x.png
check "missing --in and --out fail before the model is opened" fails_with "missing required" "$BIN" --model "$work/none.rmbg"
check "pipe: garbage on stdin fails cleanly" fails_with "failed to decode" run --in - --out x.png <broken/b.jpg

# Zoom and region. A small subject on a large plain frame is what --zoom is for.
magick -size 2000x1400 xc:'#808890' plain.png
magick up.png -resize 260x small.png
magick plain.png small.png -geometry +300+500 -composite one.png
magick plain.png small.png -geometry +300+500 -composite small.png -geometry +640+500 -composite pair.png
magick plain.png small.png -geometry +0+0 -composite corner.png
opaque_in() { magick "$1" -crop "$2" +repage -alpha extract -format '%[fx:mean]' info:; }
above() { awk -v v="$1" -v t="$2" 'BEGIN { exit !(v > t) }'; }
same_as_plain_run() {
    run --in "$1" --out p.png --raw-alpha pa.png "${@:2}" >/dev/null && run --in "$1" --out z.png --raw-alpha za.png --zoom --stats "${@:2}" 2>z.err >/dev/null &&
        grep -q 'stats zoom: skipped' z.err && cmp p.png z.png && cmp pa.png za.png
}
check "zoom: a large subject is byte-identical to no --zoom" same_as_plain_run up.jpg
check "zoom: skipped run with --feather is byte-identical" same_as_plain_run up.jpg --feather 3
check "zoom: skipped run with --bg blur and --decontaminate is byte-identical" same_as_plain_run up.jpg --bg blur:6 --decontaminate
check "zoom: empty mask is byte-identical" same_as_plain_run white.png
zoomed() { run --in one.png --out zo.png --zoom --stats 2>z.err && grep -q 'stats zoom: applied' z.err && run --in one.png --out zp.png && ! cmp -s zo.png zp.png && above "$(opaque_in zo.png 260x180+300+500)" 0.2; }
check "zoom: a small subject gets a second pass" zoomed
outside() { [ "$(magick zo.png -alpha extract -region 700x500+1200+0 -format '%[fx:maxima]' -crop 700x500+1200+0 info:)" = 0 ]; }
check "zoom: nothing far from the subject" outside
pair() { run --in pair.png --out two.png --zoom --stats 2>z.err && grep -q 'stats zoom: applied' z.err && above "$(opaque_in two.png 260x180+300+500)" 0.2 && above "$(opaque_in two.png 260x180+640+500)" 0.2; }
check "zoom: two subjects both survive" pair
corner() { run --in corner.png --out co.png --zoom --stats 2>z.err && grep -q 'stats zoom: applied, crop [0-9x]*+0+' z.err && above "$(opaque_in co.png 260x180+0+0)" 0.2; }
check "zoom: subject in a corner" corner
zoom_all() {
    run --in one.png --zoom --feather 2 --decontaminate --refine-edges --bg blur:5 --raw-alpha m.png --out all.png && [ "$(dims all.png)" = 2000x1400 ] && [ "$(dims m.png)" = 2000x1400 ] &&
        run --in one.png --zoom --trim --pad 4 --shadow --canvas 300x300 --bg '#ffffff' --out prod.png && [ "$(dims prod.png)" = 300x300 ] &&
        run --in one.png --zoom --bg up.jpg --out bgi.webp && is_webp bgi.webp
}
check "zoom: works with the other options" zoom_all
zoom_pipe() { run --in - --out - --zoom <one.png >zp.png 2>/dev/null && cmp zp.png zo.png; }
check "zoom: stdin to stdout" zoom_pipe

region_left() {
    run --in pair.png --region 270,470,320,240 --out left.png && above "$(opaque_in left.png 260x180+300+500)" 0.2 &&
        [ "$(magick left.png -alpha extract -region 320x240+270+470 -evaluate set 0 +region -format '%[fx:maxima]' info:)" = 0 ]
}
check "region: keeps the subject inside, clears everything outside" region_left
region_feather() {
    run --in pair.png --region 270,470,320,240 --feather 9 --raw-alpha rm.png --bg '#ff0000' --out rf.png && [[ "$(pixel rf.png 660 560)" == FF0000* ]] &&
        [ "$(magick rm.png -region 320x240+270+470 -evaluate set 0 +region -format '%[fx:maxima]' info:)" = 0 ]
}
check "region: --feather does not spread past the rectangle" region_feather
region_full() {
    local all="0,0,${size%x*},${size#*x}" fx="--bg blur:9 --feather 2 --decontaminate"
    run --in up.jpg --region "$all" --out rw.png && cmp rw.png up.png &&
        run --in up.jpg $fx --out fx.png && run --in up.jpg --region "$all" $fx --out rfx.png && cmp fx.png rfx.png
}
check "region: the whole image is byte-identical to no --region" region_full
region_clip() { run --in pair.png --region -100,-100,690,810 --out rc.png 2>rc.err && grep -q 'clipped to 0,0,590,710' rc.err && above "$(opaque_in rc.png 260x180+300+500)" 0.2; }
check "region: a partly outside rectangle is clipped with a warning" region_clip
region_exif() {
    run --in up.jpg --region 10,20,300,200 --out ru.png && run --in exif/o6.jpg --region 10,20,300,200 --out ro.png && close ru.png ro.png
}
check "region: coordinates are of the upright image" region_exif
check "region: outside the image" fails_with "is outside" run --in up.jpg --region 9000,0,10,10 --out x.png
check "region: empty rectangle" fails_with "is empty" run --in up.jpg --region 0,0,0,10 --out x.png
check "region: malformed" fails_with "expected X,Y,W,H" run --in up.jpg --region 1,2,3 --out x.png
check "region: with --zoom is refused" fails_with "cannot be combined" run --in up.jpg --region 0,0,9,9 --zoom --out x.png
region_batch() {
    mkdir rb && cp pair.png rb/a.png && cp up.jpg rb/b.jpg || return 1
    run --in rb --region 640,470,320,240 --out rb_out >rb.txt 2>rb.err
    [ $? = 1 ] && [ -f rb_out/a.png ] && [ ! -e rb_out/b.png ] && grep -q 'outside.*b.jpg' rb.err && grep -q '1 succeeded, 1 failed' rb.txt
}
check "region: in a batch a rectangle that misses one file fails only that file" region_batch
check "video rejects --zoom" fails_with "not video" run --in clip.mp4 --out v.mov --zoom
check "video rejects --region" fails_with "not video" run --in clip.mp4 --out v.mov --region 0,0,9,9
check "bench rejects --zoom" fails_with "not video or --bench" run --bench --bench-dir bdir --zoom

# Model lookup, with every source controlled.
mkdir -p exe xdg/brmbg home/.local/share/brmbg
cp "$BIN" exe/brmbg
bare() { env -u BRMBG_MODEL -u XDG_DATA_HOME HOME="$work/nohome" "$@" --in up.jpg --out m.png; }
missing_model() {
    local err
    err="$(bare env XDG_DATA_HOME="$work/noxdg" "$work/exe/brmbg" 2>&1)" && return 1
    echo "$err"
    [[ "$err" == *"$work/exe/isnet-general-use.fp16.rmbg"* && "$err" == *"$work/noxdg/brmbg/"* ]]
}
check "model: the error lists every path tried" missing_model
check "model: a missing BRMBG_MODEL is an error" fails_with "points to a missing file" bare env BRMBG_MODEL="$work/none.rmbg" "$work/exe/brmbg"
check "model: BRMBG_MODEL" bare env BRMBG_MODEL="$MODEL" "$work/exe/brmbg"
ln -s "$MODEL" xdg/brmbg/isnet-general-use.fp16.rmbg
check "model: XDG_DATA_HOME" bare env XDG_DATA_HOME="$work/xdg" "$work/exe/brmbg"
ln -s "$MODEL" home/.local/share/brmbg/isnet-general-use.fp16.rmbg
check "model: ~/.local/share default" bare env HOME="$work/home" "$work/exe/brmbg"
ln -s "$MODEL" exe/isnet-general-use.fp16.rmbg
check "model: next to the executable" bare "$work/exe/brmbg"
check "model: --model wins and is not replaced" fails_with "failed to open" "$BIN" --model "$work/none.rmbg" --in up.jpg --out m.png

echo
if [ "$failures" = 0 ]; then
    echo "all checks passed"
else
    echo "$failures check(s) failed"
    exit 1
fi
