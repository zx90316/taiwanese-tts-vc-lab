"""Intelligibility: Whisper transcript vs intended text -> character error rate.
Both sides are converted to Traditional (OpenCC s2tw) and stripped of punctuation before comparing.

  python eval_cer.py ../data/lines_final.json "out/*.wav" [--model medium]
The line is looked up from the file name: the first `<letter><digit>_` token (f1_..., w3_...)."""
import argparse
import glob
import json
import os
import re
import unicodedata

from faster_whisper import WhisperModel
from opencc import OpenCC

ap = argparse.ArgumentParser()
ap.add_argument("lines")
ap.add_argument("globs", nargs="+")
ap.add_argument("--model", default="medium")
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
LINES = json.load(open(a.lines, encoding="utf-8"))
to_tw = OpenCC("s2tw").convert


def norm(s):
    return re.sub(r"[\W_]+", "", to_tw(unicodedata.normalize("NFKC", s).lower()))


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return d[len(h)] / max(1, len(r))


m = WhisperModel(a.model, device=a.device, compute_type="int8" if a.device == "cpu" else "float16")
scores = []
for p in [f for g in a.globs for f in sorted(glob.glob(g))]:
    k = re.search(r"(?:^|_)([a-z]\d)_", os.path.basename(p)).group(1)
    seg, _ = m.transcribe(p, language="zh", beam_size=5, initial_prompt="以下是台灣華語。")
    hyp = "".join(s.text for s in seg)
    c = cer(LINES[k], hyp)
    scores.append(c)
    print(f"{c:.3f}  {p}  | {hyp}", flush=True)
if scores:
    print(f"mean CER {sum(scores) / len(scores):.3f} over {len(scores)} files")
