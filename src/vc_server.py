"""Small local Seed-VC service: keeps the models loaded so each conversion takes seconds, not a reload.
Runs on CPU by default so a local LLM can keep the GPU (about 7.5 s for a 7 s sentence on a laptop CPU).

  python vc_server.py [--port 8765] [--gpu]
  POST /vc {"src": "<wav path>", "out": "<wav path>"}   -> {"out": ..., "seconds": ...}
  GET  /health                                          -> {"ok": true}

Settings: target = VC_TARGET, cfg 1.0, 50 diffusion steps, 0.3 s lead-in pad trimmed afterwards.
Exits after --idle-exit seconds without requests, so a client can start it on demand."""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--idle-exit", type=int, default=3600)
a = ap.parse_args()
if not a.gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # must happen before torch is imported

import glob
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf
import torchaudio

from common import SEED_VC_DIR, VC_TARGET, use_seed_vc

PAD = 0.3
use_seed_vc()
os.chdir(SEED_VC_DIR)
import inference


def _save(path, wav, sr, **kw):
    sf.write(path, wav.squeeze(0).numpy() if wav.dim() > 1 else wav.numpy(), sr)


torchaudio.save = inference.torchaudio.save = _save
_cache = {}
_orig = inference.load_models


def _cached(args):
    if "m" not in _cache:
        _cache["m"] = _orig(args)
    return _cache["m"]


inference.load_models = _cached
lock = threading.Lock()
last = [time.time()]


def convert(src, out):
    with lock, tempfile.TemporaryDirectory() as td:
        w, sr = sf.read(src)
        if w.ndim > 1:
            w = w.mean(1)
        padded = os.path.join(td, "src.wav")
        sf.write(padded, np.concatenate([np.zeros(int(PAD * sr)), w]), sr)
        ns = argparse.Namespace(source=padded, target=VC_TARGET, output=td, diffusion_steps=50, length_adjust=1.0,
                                inference_cfg_rate=1.0, f0_condition=False, auto_f0_adjust=False, semi_tone_shift=0,
                                checkpoint=None, config=None, fp16=a.gpu)
        inference.main(ns)
        v, vsr = sf.read(glob.glob(os.path.join(td, "vc_*.wav"))[0])
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        sf.write(out, v[int(PAD * vsr):], vsr, subtype="PCM_16")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, {"ok": True}) if self.path == "/health" else self._send(404, {})

    def do_POST(self):
        last[0] = time.time()
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            t = time.time()
            convert(req["src"], req["out"])
            self._send(200, {"out": req["out"], "seconds": round(time.time() - t, 1)})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})
        last[0] = time.time()

    def log_message(self, *args):
        pass


def _idle():
    while True:
        time.sleep(60)
        if time.time() - last[0] > a.idle_exit and not lock.locked():
            os._exit(0)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)  # local only
    warm = os.path.join(tempfile.gettempdir(), "vc_warmup.wav")  # load the models before announcing readiness
    sf.write(warm, np.zeros(16000, np.float32), 16000)
    convert(warm, warm)
    threading.Thread(target=_idle, daemon=True).start()
    print("ready", flush=True)
    srv.serve_forever()
