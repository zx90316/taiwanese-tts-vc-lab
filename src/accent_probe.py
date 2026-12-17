"""Tone-based accent probe: does a system read Taiwanese or mainland tones?

Seven words whose standard tone differs between Taiwan and mainland Mandarin (data/lines_accent.json):
  w1 危險, w2 微笑, w6 微波, w7 危機   危/微 wéi (TW, rising)  vs wēi (CN, level)    -> syllable 1
  w3 星期                              期 qí  (TW, rising)   vs qī  (CN, level)    -> syllable 2
  w5 期待                              期 qí  (TW, rising)   vs qī  (CN, level)    -> syllable 1
  w4 垃圾                              垃 lè  (TW, falling)  vs lā  (CN, level)    -> syllable 1
Slope = semitone change between the first and last third of the syllable's voiced F0 (pyin). A take counts as the
Taiwanese reading when the slope has the Taiwanese sign and |slope| > 1.5 semitones.

  python accent_probe.py ROOT      # ROOT/<system>/w1_*.wav ... one folder per system, any number of takes per word
"""
import glob
import os
import sys

import librosa
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "acc"
RULE = {"w1": (0, +1), "w2": (0, +1), "w3": (1, +1), "w4": (0, -1),  # (syllable index, Taiwanese slope sign)
        "w5": (0, +1), "w6": (0, +1), "w7": (0, +1)}
WORDS = {"w1": "危險", "w2": "微笑", "w3": "星期", "w4": "垃圾", "w5": "期待", "w6": "微波", "w7": "危機"}
TH = 1.5


def syllables(f0, voiced):
    idx = np.where(voiced)[0]
    if len(idx) < 6:
        return []
    runs, start = [], idx[0]
    for x, y in zip(idx[:-1], idx[1:]):
        if y - x > 2:
            runs.append((start, x))
            start = y
    runs.append((start, idx[-1]))
    runs = [r for r in runs if r[1] - r[0] >= 4]
    if len(runs) >= 2:  # keep the two longest voiced runs, in time order
        return sorted(sorted(runs, key=lambda r: r[1] - r[0])[-2:])
    s, e = runs[0] if runs else (idx[0], idx[-1])  # one continuous run: split in the middle
    mid = (s + e) // 2
    return [(s, mid), (mid + 1, e)]


def slope(f0, seg):
    x = f0[seg[0]:seg[1] + 1]
    x = x[~np.isnan(x)]
    if len(x) < 4:
        return np.nan
    st = 12 * np.log2(x / np.median(x))
    n = max(1, len(st) // 3)
    return float(np.median(st[-n:]) - np.median(st[:n]))


res = {}
for sysdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    for f in sorted(glob.glob(os.path.join(sysdir, "*.wav"))):
        keys = [w for w in RULE if os.path.basename(f).replace("vc_", "").startswith(w)]
        if not keys:
            continue
        y, sr = librosa.load(f, sr=16000)
        y, _ = librosa.effects.trim(y, top_db=30)
        f0, vf, _ = librosa.pyin(y, fmin=80, fmax=700, sr=sr, frame_length=1024, hop_length=160)
        segs = syllables(f0, vf)
        if len(segs) < 2:
            continue
        res.setdefault(os.path.basename(sysdir), {}).setdefault(keys[0], []).append(slope(f0, segs[RULE[keys[0]][0]]))

print("system           " + "  ".join(f"{WORDS[w]:>12}" for w in RULE) + "   TW-reading takes")
for name, d in res.items():
    cells, tw, tot = [], 0, 0
    for w, (_, sign) in RULE.items():
        v = [x for x in d.get(w, []) if not np.isnan(x)]
        k = sum(1 for x in v if x * sign > TH)
        tw += k
        tot += len(v)
        cells.append(f"{np.mean(v):+5.1f}({k}/{len(v)})" if v else "     n/a    ")
    print(f"{name:<16} " + "  ".join(f"{c:>12}" for c in cells) + f"   {tw}/{tot}")
