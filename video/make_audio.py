#!/usr/bin/env python3
"""Generate beat-locked narration and stereo synth bed for brmbg launch video.

Synthesizes narration via kokoro.blood on macm6 in a single batched SSH call,
then composes the 48 kHz stereo music track, SFX hits, and sidechain ducking
on the local machine.
"""

import argparse
import io
import json
import shlex
import subprocess
import tarfile
import tempfile
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 48000
TIMELINE = json.loads((HERE / "src/timeline.json").read_text())
BEAT = TIMELINE["framesPerBeat"] / TIMELINE["fps"]
PEAKS_PER_SECOND = 120

SCENE_START, SCENE_BEATS, total = {}, {}, 0
for scene in TIMELINE["scenes"]:
    SCENE_START[scene["id"]], SCENE_BEATS[scene["id"]] = total, scene["beats"]
    total += scene["beats"]
LENGTH = int(round(total * BEAT * RATE))

CHORDS = [
    [146.83, 220.00, 261.63, 329.63, 349.23],  # Dm9
    [116.54, 174.61, 220.00, 293.66, 349.23],  # BbMaj9
    [174.61, 220.00, 261.63, 329.63, 392.00],  # FMaj9
    [130.81, 196.00, 246.94, 293.66, 329.63],  # CMaj9
]
noise = np.random.default_rng(187)


def seconds(n):
    return np.arange(int(round(n * RATE))) / RATE


def add(track, sound, at, gain=1.0, pan=0.0):
    start = int(round(at * RATE))
    if start < 0:
        sound = sound[-start:]
        start = 0
    sound = sound[: max(0, LENGTH - start)]
    if len(sound) == 0:
        return
    track[start : start + len(sound), 0] += sound * gain * np.sqrt((1 - pan) / 2) * 1.414
    track[start : start + len(sound), 1] += sound * gain * np.sqrt((1 + pan) / 2) * 1.414


def smooth(x, width):
    return np.convolve(x, np.ones(width) / width, "same")


def thump(low, high, fall, decay):
    t = seconds(decay * 5)
    phase = low * t + (high - low) * (1 - np.exp(-t * fall)) / fall
    return np.sin(2 * np.pi * phase) * np.exp(-t / decay) * np.minimum(t * 600, 1)


def pluck(freq):
    t = seconds(0.7)
    return (
        np.sin(2 * np.pi * freq * t + 1.8 * np.exp(-t * 14) * np.sin(4 * np.pi * freq * t))
        * np.exp(-t * 8)
        * np.minimum(t * 900, 1)
    )


def bass(freq, length):
    t = seconds(length)
    fade = np.minimum(t * 200, 1) * np.minimum((length - t) * 60, 1)
    return (
        np.tanh(1.6 * (np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t)))
        * fade
        * np.exp(-t * 2.2)
    )


def pad(chord, length):
    t = seconds(length + 0.8)
    swell = np.minimum(t / 0.5, 1) * np.minimum((length + 0.8 - t) / 0.8, 1)
    out = np.zeros_like(t)
    for i, freq in enumerate(chord):
        for detune in (-0.6, 0.5):
            for k in range(1, 6):
                out += np.sin(2 * np.pi * (freq + detune) * k * t + i * 1.7 + k) / k**2.1
    return out * swell / len(chord) / 2


def hat(decay=0.03):
    t = seconds(0.12)
    raw = noise.standard_normal(len(t))
    return (raw - smooth(raw, 6)) * np.exp(-t / decay)


def clap():
    t = seconds(0.25)
    raw = noise.standard_normal(len(t))
    return (smooth(raw, 5) - smooth(raw, 40)) * np.exp(-t / 0.055)


def riser(length):
    t = seconds(length)
    raw = noise.standard_normal(len(t))
    return (raw - smooth(raw, 12)) * (t / length) ** 3


def drip():
    t = seconds(0.4)
    freq = 380 + 1500 * np.minimum(t / 0.07, 1) ** 2
    return np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.exp(-t * 16) * np.minimum(t * 400, 1)


def sweep():
    t = seconds(0.6)
    raw = noise.standard_normal(len(t))
    hi = raw - smooth(raw, 10)
    env = np.sin(np.pi * (t / 0.6)) ** 1.4
    tone = np.sin(2 * np.pi * np.cumsum(520 + 1400 * (t / 0.6) ** 2) / RATE) * 0.15
    return (hi * 0.4 + tone) * env


def boom():
    return np.tanh(2 * thump(38, 120, 18, 0.45))


def chord_at(beat):
    return CHORDS[int(beat // 4) % 4]


def heartbeat(track, at, gain):
    add(track, thump(46, 95, 40, 0.09), at, gain)
    add(track, thump(52, 88, 40, 0.07), at + 0.26, gain * 0.7)


def music():
    dry, wet = np.zeros((LENGTH, 2)), np.zeros((LENGTH, 2))
    size_reveal = SCENE_START["size"] + 7.75
    photo_slam = SCENE_START["photo"] + 2.4
    hook_sweep = SCENE_START["hook"] + 1.5
    race_cut = SCENE_START["race"] + 1.5 + 2.0 / BEAT
    end_morph = SCENE_START["end"] + 7.75

    def groove(beat):
        if beat < SCENE_START["title"] or beat >= SCENE_START["end"]:
            return "heart"
        if size_reveal <= beat < SCENE_START["photo"]:
            return "still"
        if SCENE_START["network"] <= beat < SCENE_START["modes"]:
            return "ticking"
        if SCENE_START["race"] + 1.5 <= beat < SCENE_START["race"] + 10.0:
            return "racing"
        return "full"

    for beat in range(0, total, 4):
        add(wet, pad(chord_at(beat), 4 * BEAT), beat * BEAT, 0.16)
        add(dry, pad(chord_at(beat), 4 * BEAT), beat * BEAT, 0.16)

    for step in range(total * 4):
        beat = step / 4
        kind, at, chord = groove(beat), beat * BEAT, chord_at(beat)
        if kind == "heart":
            if beat % 2 == 0 and beat < total - 3:
                heartbeat(dry, at, 0.75)
            if beat >= SCENE_START["end"] + 8.5 and step % 2 == 0 and beat < total - 3:
                add(wet, pluck(chord[(step // 2) % 5] * 2), at, 0.10, 0.5 * (-1) ** (step // 2))
            continue
        if kind in ("full", "racing") and beat % 1 == 0:
            add(dry, thump(47, 160, 38, 0.13), at, 0.70)
        if kind == "full" and beat % 2 == 1:
            add(dry, clap(), at, 0.52)
            add(wet, clap(), at, 0.12)
        if kind == "full" and beat % 4 in (0, 1.5, 2.5, 3.25):
            add(dry, bass(chord[0] / 2, 0.75 * BEAT), at, 0.34)
        if kind == "racing" and step % 2 == 0:
            add(dry, bass(chord[0] / 2, 0.45 * BEAT), at, 0.34)
        if kind != "still" and (step % 2 == 0 or kind == "racing"):
            add(dry, hat(0.05 if step % 4 == 2 else 0.018), at, 0.10 if step % 4 == 2 else 0.055, 0.25)
        order = [0, 2, 4, 1, 3, 2, 4, 3]
        if kind == "racing" or step % 2 == 0 or (kind == "full" and step % 8 in (3, 5)):
            note = chord[order[step % 8]] * (4 if kind == "racing" else 2)
            level = {"full": 0.13, "racing": 0.13, "ticking": 0.09, "still": 0.10}[kind]
            side = 0.55 * (-1) ** step
            add(dry, pluck(note), at, level, side)
            add(wet, pluck(note), at, level * 0.8, -side)
            add(dry, pluck(note), at + 0.75 * BEAT, level * 0.35, -side)

    for scene in TIMELINE["scenes"][1:]:
        cut = SCENE_START[scene["id"]] * BEAT
        add(dry, riser(1.2 * BEAT), cut - 1.2 * BEAT, 0.07)
        add(dry, drip(), cut - 0.02, 0.34)
        add(wet, drip(), cut - 0.02, 0.50)
        add(dry, boom(), cut, 0.42)

    add(wet, sweep(), hook_sweep * BEAT, 0.24)
    for beat in (size_reveal, photo_slam, race_cut, end_morph):
        add(dry, boom(), beat * BEAT, 0.52)
        add(wet, drip(), beat * BEAT, 0.38)

    t = seconds(1.6)
    tail = noise.standard_normal((len(t), 2)) * np.exp(-t * 3.6)[:, None]
    tail /= np.sqrt((tail**2).sum(axis=0))
    size = 2 ** int(np.ceil(np.log2(LENGTH + len(t))))
    echo = np.fft.irfft(
        np.fft.rfft(wet, size, axis=0) * np.fft.rfft(tail, size, axis=0), size, axis=0
    )[:LENGTH]
    return dry + 0.9 * echo


def normalize_wav_bytes(data):
    with wave.open(io.BytesIO(data)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2), (
            f"unexpected wav format: {f.getparams()}"
        )
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768.0
    loud = np.flatnonzero(np.abs(samples) > 0.012)
    if len(loud) == 0:
        raise ValueError("synthesized line is silent")
    samples = samples[max(0, loud[0] - 480) : loud[-1] + 1900]
    samples = np.interp(np.arange(len(samples) * 2) / 2, np.arange(len(samples)), samples)
    active = samples[np.abs(samples) > 0.02]
    return samples * 0.15 / np.sqrt((active**2).mean())


def synth_remote_batch(host, binary, weights, lines):
    """Synthesize all lines on macm6 in one SSH call and return list of normalized float arrays."""
    cmds = [
        "set -euo pipefail",
        'TMP=$(mktemp -d /tmp/rmbg-tts-XXXXXX)',
        'trap "rm -rf $TMP" EXIT',
    ]
    for i, line in enumerate(lines):
        txt = shlex.quote(line["say"])
        voice = shlex.quote(line["voice"])
        cmds.append(f'printf "%s\\n" {txt} > "$TMP/line_{i}.txt"')
        cmds.append(
            f'{shlex.quote(binary)} --model {shlex.quote(weights)} --voice {voice} '
            f'--in "$TMP/line_{i}.txt" --out "$TMP/line_{i}.wav" >&2'
        )
    cmds.append('tar -cf - -C "$TMP" ' + " ".join(f"line_{i}.wav" for i in range(len(lines))))
    script = "\n".join(cmds)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, script],
        check=True,
        stdout=subprocess.PIPE,
    )
    out = []
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        for i in range(len(lines)):
            member = tf.extractfile(f"line_{i}.wav")
            assert member is not None, f"missing line_{i}.wav in tar stream"
            out.append(normalize_wav_bytes(member.read()))
    return out


def save(path, stereo):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="macm6")
    parser.add_argument("--binary", default="/tmp/kokoro-tts/kokoro.blood")
    parser.add_argument("--weights", default="/tmp/kokoro-tts/weights.bin")
    parser.add_argument("--local", action="store_true", help="Run kokoro.blood locally instead of via SSH")
    args = parser.parse_args()

    if args.local:
        line_waves = []
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for i, line in enumerate(TIMELINE["lines"]):
                t_path = folder / f"line_{i}.txt"
                w_path = folder / f"line_{i}.wav"
                t_path.write_text(line["say"] + "\n")
                subprocess.run(
                    [args.binary, "--model", args.weights, "--voice", line["voice"], "--in", str(t_path), "--out", str(w_path)],
                    check=True,
                )
                line_waves.append(normalize_wav_bytes(w_path.read_bytes()))
    else:
        line_waves = synth_remote_batch(args.host, args.binary, args.weights, TIMELINE["lines"])

    voice = np.zeros(LENGTH)
    spoken, busy_until, errors = [], 0, []
    for line, samples in zip(TIMELINE["lines"], line_waves):
        start = int(round((SCENE_START[line["scene"]] + line["at"]) * BEAT * RATE))
        end = start + len(samples)
        scene_end = int(round((SCENE_START[line["scene"]] + SCENE_BEATS[line["scene"]]) * BEAT * RATE))
        dur = len(samples) / RATE
        print(
            f"[{line['scene']:>7} @{line['at']:5.2f}b] {dur:4.2f}s  "
            f"(scene room {(scene_end - start) / RATE:4.2f}s, gap {(start - busy_until) / RATE:+5.2f}s)  {line['say']}"
        )
        if start < busy_until:
            errors.append(f"{line['say']!r} starts {(busy_until - start) / RATE:.2f} s before previous ends")
        if end > scene_end:
            errors.append(f"{line['say']!r} runs {(end - scene_end) / RATE:.2f} s past its scene")
        voice[start : min(end, LENGTH)] += samples[: max(0, LENGTH - start)]
        busy_until = max(busy_until, end)
        spoken.append({"seconds": round(dur, 4)})
    if errors:
        raise AssertionError("\n".join(errors))

    envelope = smooth(np.abs(voice), RATE // 12)
    duck = 1 - 0.62 * np.clip(smooth(envelope, RATE // 5) / 0.05, 0, 1)
    bed = music()
    bed *= 0.42 / np.percentile(np.abs(bed), 99.5)
    fade = np.minimum((LENGTH - np.arange(LENGTH)) / (2.4 * RATE), 1)
    mix = np.tanh(1.15 * (bed * duck[:, None] * fade[:, None] + voice[:, None] * 1.25)) / np.tanh(1.15)

    out = HERE / "public/generated"
    out.mkdir(parents=True, exist_ok=True)
    save(out / "mix.wav", mix * 0.94 / np.abs(mix).max())

    width = RATE // PEAKS_PER_SECOND
    peaks = np.abs(voice[: LENGTH // width * width]).reshape(-1, width).max(axis=1)
    (HERE / "src/generated.json").write_text(
        json.dumps(
            {
                "peaksPerSecond": PEAKS_PER_SECOND,
                "peaks": [round(float(p), 3) for p in peaks / peaks.max()],
                "lines": spoken,
            }
        )
    )
    print(f"wrote {out / 'mix.wav'} ({LENGTH / RATE:.2f}s, {len(spoken)} lines)")


if __name__ == "__main__":
    main()
