# brmbg launch video

60-second 1920x1080 60 fps Remotion video for `brmbg` v0.1.0.

Narration is synthesized with `kokoro.blood` v0.3.0 on an Apple M6 Mac, and `make_audio.py` builds the 48 kHz stereo music track and sidechain ducking. `brmbg` supports Metal on macOS and Vulkan 1.2 on Linux; all cutouts, bokeh renders, and 1080p video overlays in `public/media/` are produced by `./brmbg` using `isnet-general-use.fp16.rmbg`.

## Commands

```sh
npm install
uv run --with numpy python make_audio.py
npm run typecheck
npm run studio
npm run render
```

`src/timeline.json` controls scene lengths (in 0.6 s beats at 60 fps) and spoken lines. `make_audio.py` stops if any spoken line overlaps the previous line or runs past its scene.
