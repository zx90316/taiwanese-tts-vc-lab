"""Split one long, single-speaker recording into 2-15 s chunks at pauses (ffmpeg silencedetect).
The chunks are the reference set for the timbre score and the pool for make_target_clean.py.

  python make_dataset.py voice.wav [--out SPEAKER_DIR] [--noise=-35dB] [--min-silence 0.35]

Speech with no detected pause stays one chunk (it can exceed 15 s). For audio with background noise or music,
raise the threshold, e.g. --noise=-25dB --min-silence 0.25 (write --noise=..., since the value starts with '-').

Use only recordings you have the right to use; cloning an identifiable real person's voice needs their consent."""
import argparse
import os
import re
import subprocess

import soundfile as sf

from common import SPEAKER_DIR

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--out", default=SPEAKER_DIR)
ap.add_argument("--noise", default="-35dB")
ap.add_argument("--min-silence", type=float, default=0.35)
a = ap.parse_args()

log = subprocess.run(["ffmpeg", "-hide_banner", "-i", a.src, "-af", f"silencedetect=noise={a.noise}:d={a.min_silence}", "-f", "null", "-"],
                     capture_output=True, text=True, errors="ignore").stderr
starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]

audio, sr = sf.read(a.src)
total = len(audio) / sr
speech = []  # speech = gaps between silences
for b in [0.0] + ends:
    nxt = next((s for s in starts if s > b), total)
    if nxt - b > 0.3:
        speech.append((b, nxt))
chunks, cur = [], None
for s, e in speech:  # merge neighbouring speech runs up to 15 s
    if cur is None:
        cur = [s, e]
    elif e - cur[0] <= 15:
        cur[1] = e
    else:
        chunks.append(cur)
        cur = [s, e]
if cur:
    chunks.append(cur)

os.makedirs(a.out, exist_ok=True)
n = 0
for s, e in chunks:
    if e - s < 2:
        continue
    sf.write(os.path.join(a.out, f"chunk_{n:03d}.wav"), audio[int(max(0, s - 0.05) * sr): int(min(total, e + 0.1) * sr)], sr)
    n += 1
print("chunks:", n, "total sec:", round(sum(e - s for s, e in chunks if e - s >= 2)))
