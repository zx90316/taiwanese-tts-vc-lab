"""Best-of-N selection study: score every take in a pool once, then simulate selection rules offline.

Pool layout: POOL/<key>_<take>.wav, several takes per line (e.g. clone_vc.py with --seeds 1 2 3 ... writes <key>_s<seed>.wav).
Takes of a line are ordered by file name. Rule: per line keep the take with the highest timbre + w * PESQ among the
first n takes; the table shows the mean timbre / PESQ / MOS of the picks.

  NMR="a.wav;b.wav" python select_sim.py POOL
Scores are cached in POOL/scores.json."""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

POOL = sys.argv[1]
cache = os.path.join(POOL, "scores.json")
if os.path.exists(cache):
    S = json.load(open(cache))
else:
    from eval_quality import score
    S = {os.path.basename(f): list(score(f)) for f in sorted(glob.glob(os.path.join(POOL, "*_*.wav")))}
    json.dump(S, open(cache, "w"), indent=1)

takes = defaultdict(list)
for name in sorted(S):
    takes[name.rsplit("_", 1)[0]].append(S[name])
nmax = max(len(v) for v in takes.values())
print(f"{'rule':<22}{'timbre':>8}{'PESQ':>7}{'MOS':>7}")
for w in (0.15, 0.3, 0.5, 1.0):
    for n in sorted({1, 2, 3, 5, nmax} & set(range(1, nmax + 1))):
        picks = [max(v[:n], key=lambda x: x[0] + w * x[1]) for v in takes.values()]
        m = np.mean(picks, 0)
        print(f"w={w:<5} best-of-{n:<8}{m[0]:>8.3f}{m[1]:>7.2f}{m[2]:>7.2f}")
