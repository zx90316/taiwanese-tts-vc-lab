"""Per-group averages of three automatic scores:
  timbre  CAM++ cosine to the mean embedding of the target-voice chunks (SPEAKER_DIR). A held-out real clip scored 0.83.
  PESQ    SQUIM objective PESQ estimate: signal cleanliness, not naturalness.
  MOS     SQUIM subjective predicted MOS. It needs a clean non-matching reference (NMR); we average over several, set with
          NMR="a.wav;b.wav". Results can depend on the NMR set, so check that a ranking holds under more than one set.

  python eval_quality.py label=glob [label=glob ...]
"""
import glob
import os
import sys

import librosa
import numpy as np
import torch
from torchaudio.pipelines import SQUIM_OBJECTIVE, SQUIM_SUBJECTIVE

from common import embed, load_campplus, speaker_centroid

if not os.environ.get("NMR"):
    raise SystemExit('Set NMR="clean_ref1.wav;clean_ref2.wav" (clean speech of other speakers, used by the MOS model)')
L = lambda p: librosa.load(p, sr=16000)[0]
cam = load_campplus()
obj = SQUIM_OBJECTIVE.get_model().eval()
subj = SQUIM_SUBJECTIVE.get_model().eval()
centroid = speaker_centroid(cam)
NMR = [L(p) for p in os.environ["NMR"].split(";")]


def score(path):
    w = L(path)
    t = torch.tensor(w).unsqueeze(0)
    with torch.no_grad():
        pesq = float(obj(t)[1])
        mos = float(np.mean([float(subj(t, torch.tensor(n).unsqueeze(0))) for n in NMR]))
    return float(embed(cam, w) @ centroid), pesq, mos


if __name__ == "__main__":
    print(f"{'label':<28}{'n':>3}{'timbre':>8}{'PESQ':>7}{'MOS':>7}")
    for arg in sys.argv[1:]:
        label, pat = arg.split("=", 1)
        rows = [score(f) for f in sorted(glob.glob(pat))]
        if not rows:
            print(f"{label:<28}  0  (no files)")
            continue
        r = np.array(rows).mean(0)
        print(f"{label:<28}{len(rows):>3}{r[0]:>8.3f}{r[1]:>7.2f}{r[2]:>7.2f}", flush=True)
