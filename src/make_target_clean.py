"""Build the Seed-VC target reference from the cleanest chunks of the target voice.

Seed-VC copies the target reference's recording conditions (room, noise, codec) along with the timbre, so a
reference assembled from the acoustically cleanest chunks (SQUIM objective PESQ estimate) gives cleaner output.
In our test this alone raised the output's PESQ estimate from ~2.9 to 3.2-3.4 at the same timbre score.

  python make_target_clean.py [--seconds 25] [--out VC_TARGET]
"""
import argparse
import glob
import os

import librosa
import numpy as np
import soundfile as sf
import torch
from torchaudio.pipelines import SQUIM_OBJECTIVE

from common import SPEAKER_DIR, VC_TARGET, embed, load_campplus

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=25)
ap.add_argument("--out", default=VC_TARGET)
ap.add_argument("--mix", action="store_true", help="rank by cleanliness + closeness to the mean voice instead of cleanliness only")
a = ap.parse_args()

cam = load_campplus()
squim = SQUIM_OBJECTIVE.get_model().eval()
files = sorted(glob.glob(os.path.join(SPEAKER_DIR, "*.wav")))
ws = [librosa.load(p, sr=16000)[0] for p in files]
E = torch.stack([embed(cam, w) for w in ws])
sim = (E @ torch.nn.functional.normalize(E.mean(0), dim=0)).numpy()
with torch.no_grad():
    q = np.array([float(squim(torch.tensor(w).unsqueeze(0))[1]) for w in ws])
for i in np.argsort(-q)[:10]:
    print(f"PESQ~{q[i]:.2f} sim={sim[i]:.3f} {os.path.basename(files[i])}")

z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
score = z(q) + z(sim) if a.mix else z(q)
out, tot = [], 0.0
for i in np.argsort(-score):
    y, sr = librosa.load(files[i], sr=44100)
    y, _ = librosa.effects.trim(y, top_db=35)
    if tot + len(y) / sr > a.seconds + 2:
        continue
    out += [y, np.zeros(int(0.15 * sr), np.float32)]
    tot += len(y) / sr
    if tot >= a.seconds:
        break
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
sf.write(a.out, np.concatenate(out), 44100)
print(a.out, round(tot, 1), "s")
