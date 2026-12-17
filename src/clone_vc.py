"""Recommended pipeline: zero-shot clone TTS on ComfyUI (Fish Audio Drama 3) -> local Seed-VC service (vc_server.py).

Stage 1 imitates a short Taiwanese-accent reference clip, so it reads with Taiwanese rhythm and (mostly) Taiwanese
tones, and with almost no wrong characters. Stage 2 converts the timbre to the target voice.
The reference clip can be a stage-2 output of tts_vc.py (BlueMagpie -> Seed-VC): already Taiwanese-accent AND the
target timbre. Never use a line's own output as its reference when evaluating.

ComfyUI node: DramaCloneTTS from https://github.com/zx90316/drama3-zhen-expert-pruning (comfyui/DramaCloneTTS),
running the zh/en expert-pruned Drama 3 GGUF (fits a 24 GB GPU). Any node with the same inputs works (--node).

  python vc_server.py &                                   # stage 2 service (CPU by default)
  python clone_vc.py ../data/lines_final.json out --server http://127.0.0.1:8188 \
      --ref ref_tw.wav --ref-text "參考音檔一字不差的逐字稿" --seeds 13 1013
Outputs: out/raw/<key>_s<seed>.wav (stage 1) and out/<key>_s<seed>.wav (converted). --no-vc skips stage 2.
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request
import uuid

import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("lines", help='JSON {"key": "text"}')
ap.add_argument("out")
ap.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI base URL")
ap.add_argument("--node", default="DramaCloneTTS")
ap.add_argument("--ref", required=True, help="reference wav (3-30 s, clean, one speaker, whole sentences)")
ap.add_argument("--ref-text", default="", help="exact transcript of the reference (strongly recommended; must be in the reference's language)")
ap.add_argument("--seeds", type=int, nargs="+", default=[13])
ap.add_argument("--vc", default="http://127.0.0.1:8765", help="vc_server.py URL")
ap.add_argument("--no-vc", action="store_true")
a = ap.parse_args()


def http(path, data=None, headers=None, timeout=60):
    req = urllib.request.Request(a.server.rstrip("/") + path if path.startswith("/") else path, data, headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def upload(path):
    name = f"tts_ref_{uuid.uuid4().hex[:8]}.wav"
    b = "----" + uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in (("subfolder", "voice_ref"), ("type", "input"), ("overwrite", "true"))]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
                 + open(path, "rb").read() + b"\r\n")
    res = json.loads(http("/upload/image", b"".join(parts) + f"--{b}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={b}"}))
    return f"{res.get('subfolder', 'voice_ref')}/{res['name']}"


def synth(text, ref, seconds, seed, out):
    wf = {"1": {"class_type": a.node, "inputs": {"text": text, "reference_audio": ref, "reference_text": a.ref_text,
                                                 "reference_start": 0.0, "reference_seconds": seconds, "seed": seed,
                                                 "temperature": 1.0, "top_p": 0.9}}}
    pid = json.loads(http("/prompt", json.dumps({"prompt": wf}).encode(), {"Content-Type": "application/json"}))["prompt_id"]
    for _ in range(600):
        time.sleep(2)
        h = json.loads(http(f"/history/{pid}"))
        if pid not in h:
            continue
        if h[pid].get("status", {}).get("status_str") == "error":
            raise RuntimeError(json.dumps(h[pid]["status"])[:500])
        item = h[pid]["outputs"]["1"]["audio"][0]
        q = urllib.parse.urlencode({"filename": item["filename"], "subfolder": item.get("subfolder", ""), "type": item.get("type", "output")})
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "wb").write(http(f"/view?{q}"))
        return
    raise TimeoutError(pid)


def convert(src, out):
    body = json.dumps({"src": os.path.abspath(src), "out": os.path.abspath(out)}).encode()
    res = json.loads(http(a.vc.rstrip("/") + "/vc", body, {"Content-Type": "application/json"}, timeout=600))
    if "error" in res:
        raise RuntimeError(res["error"])


lines = json.load(open(a.lines, encoding="utf-8"))
ref = upload(a.ref)
seconds = min(30.0, max(3.0, sf.info(a.ref).duration - 0.05))
for key, text in lines.items():
    for seed in a.seeds:
        raw = os.path.join(a.out, "raw", f"{key}_s{seed}.wav")
        t = time.time()
        synth(text, ref, seconds, seed, raw)
        t1 = time.time() - t
        if not a.no_vc:
            convert(raw, os.path.join(a.out, f"{key}_s{seed}.wav"))
        print(f"{key} seed {seed}: stage1 {t1:.0f}s, total {time.time() - t:.0f}s", flush=True)
