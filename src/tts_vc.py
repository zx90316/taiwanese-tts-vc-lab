"""Two-stage pipeline: text -> local Mandarin TTS (stage 1, decides accent and rhythm) -> Seed-VC v1 (stage 2, timbre only).

  python tts_vc.py "文字" out.wav                    # BlueMagpie-TTS + Seed-VC, best of 3 takes per sentence
  python tts_vc.py ../data/lines_final.json outdir   # batch: {"name": "text"} -> outdir/<name>_final.wav
  python tts_vc.py "文字" out.wav --engine breeze    # Breeze TTS 2 as stage 1 (mainland tone readings, see REPORT.md)

Settings that came out of the A/B tests (REPORT.md):
- Seed-VC target = the cleanest ~25 s of the target voice (make_target_clean.py), cfg 1.0, 50 diffusion steps
- 0.3 s of silence is prepended before conversion (otherwise the first syllable is sometimes swallowed), then trimmed
- --best-of N: N stage-1 takes per sentence, keep the best on timbre (CAM++ cosine) + 0.15 x SQUIM PESQ estimate
- Breeze path only: input is converted to Simplified first (it misreads some Traditional characters, e.g. 紅茶)
"""
import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

from common import BREEZE_DIR, SEED_VC_DIR, VC_TARGET, embed, use_seed_vc

# Breeze clone mode needs a reference clip plus its exact transcript (any Taiwanese-accent speaker you may use).
BREEZE_REF_WAV = os.environ.get("BREEZE_REF_WAV", "")
BREEZE_REF_TEXT = os.environ.get("BREEZE_REF_TEXT", "")
VC_CFG = 1.0
Q_WEIGHT = 0.15
# Text rewrites applied before synthesis, e.g. spell out an English name the TTS reads badly:
# FIXES = [(re.compile(r"some\s*band", re.I), "桑 班德")]
FIXES = []


def prep(text):
    for pat, rep in FIXES:
        text = pat.sub(rep, text)
    return text


def split(text, limit=60):
    parts, cur = [], ""
    for piece in re.split(r"(?<=[。！？!?…])", text):
        if cur and len(cur) + len(piece) > limit:
            parts.append(cur)
            cur = ""
        cur += piece
    if cur.strip():
        parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


class TwVoice:
    def __init__(self, engine="bm"):
        from huggingface_hub import snapshot_download
        self.engine = engine
        if engine == "bm":  # BlueMagpie-TTS: native Taiwanese Mandarin readings, reads Traditional directly
            from transformers import PreTrainedTokenizerFast
            from bluemagpie import BlueMagpieModel
            d = snapshot_download("OpenFormosa/BlueMagpie-TTS", allow_patterns=["*.json", "*.bin", "*.pth", "*.txt", "*.model"])
            self.bm = BlueMagpieModel.from_local(d, tokenizer=PreTrainedTokenizerFast(tokenizer_file=os.path.join(d, "tokenizer.json")),
                                                 training=False, device="cuda")
        else:
            import sys
            sys.path.insert(0, BREEZE_DIR)
            from opencc import OpenCC
            from breeze_infer.runtime import load_runtime, resolve_device, update_generation_config_for_breeze
            from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
            if not (BREEZE_REF_WAV and BREEZE_REF_TEXT):
                raise SystemExit("Set BREEZE_REF_WAV and BREEZE_REF_TEXT for --engine breeze")
            self.t2s = OpenCC("t2s").convert
            mdir = Path(snapshot_download("BreezeBlue/Breeze-TTS-2", allow_patterns=["*.json", "*.safetensors", "audio_tokenizer/*"]))
            self.tok, self.model, self.atok = load_runtime(mdir, device=resolve_device(), attn_implementation="eager")
            update_generation_config_for_breeze(self.model)
            self.rt = FastBreezeStreamingRuntime(self.model, self.atok, FastStreamingConfig(
                max_new_tokens=1500, max_seq_len=2048, fast_all=False, fast_text_encoder=False, fast_backbone_prefill=False,
                fast_backbone_decode=False, fast_depth_decoder=False, fast_codec=False, repetition_penalty=1.1), tokenizer=self.tok)
        use_seed_vc()
        cwd = os.getcwd()
        os.chdir(SEED_VC_DIR)
        import inference
        torchaudio.save = inference.torchaudio.save = lambda p, w, sr, **k: sf.write(p, w.squeeze(0).numpy(), sr)
        self.inf = inference
        self.vc_args = argparse.Namespace(target=VC_TARGET, diffusion_steps=50, length_adjust=1.0, inference_cfg_rate=VC_CFG,
                                          f0_condition=False, auto_f0_adjust=False, semi_tone_shift=0, checkpoint=None, config=None,
                                          fp16=torch.cuda.is_available())
        models = inference.load_models(self.vc_args)
        inference.load_models = lambda a, _m=models: _m
        self.cam = models[4]  # Seed-VC's CAM++ instance, reused for scoring
        os.chdir(cwd)
        self.target_emb = embed(self.cam, librosa.load(VC_TARGET, sr=16000)[0])
        from torchaudio.pipelines import SQUIM_OBJECTIVE
        self.squim = SQUIM_OBJECTIVE.get_model().eval().to(next(self.cam.parameters()).device)

    @torch.no_grad()
    def _quality(self, w16):
        return float(self.squim(torch.tensor(w16).unsqueeze(0).to(next(self.cam.parameters()).device))[1])

    def _stage1(self, text, seed, path):
        if self.engine != "bm":
            return self._breeze(self.t2s(text), seed, path)
        torch.manual_seed(seed)
        a = self.bm.generate(target_text=text, cfg_value=2.0, inference_timesteps=10, retry_badcase=True,
                             stop_threshold=0.65, stop_consecutive=2)
        sf.write(path, a.squeeze().float().cpu().numpy(), self.bm.sample_rate)

    def _breeze(self, text, seed, path):
        from breeze_infer.runtime import set_all_seeds
        from breeze_infer.templates import get_template, prepare_inputs, select_template_name
        req = {"id": f"r{seed}", "text": text, "speaker": "S0", "ref_audio_path": BREEZE_REF_WAV, "ref_text": self.t2s(BREEZE_REF_TEXT)}
        set_all_seeds(seed)
        inp = prepare_inputs(self.tok, self.atok, self.model, [req], get_template(select_template_name(req)),
                             guidance_scale=1.0, guidance_scale_ref=None, guidance_scale_ins=None)
        with sf.SoundFile(path, "w", samplerate=self.rt.sample_rate, channels=1, subtype="PCM_16") as f:
            for ch in self.rt.iter_audio_chunks(inp, request_id=req["id"], seed=seed):
                f.write(ch.audio)

    def vc(self, src, outdir, pad=0.3):
        """Convert src to the target timbre. Lead-in silence keeps the first syllable intact; it is trimmed afterwards."""
        y, sr = sf.read(src, dtype="float32")
        sf.write(src, np.concatenate([np.zeros(int(pad * sr), np.float32), y]), sr)
        cwd = os.getcwd()
        os.chdir(SEED_VC_DIR)
        try:
            self.inf.main(argparse.Namespace(**vars(self.vc_args), source=src, output=outdir))
        finally:
            os.chdir(cwd)
        name = os.path.basename(src).split(".")[0]
        out = next(str(p) for p in Path(outdir).glob(f"vc_{name}_*.wav"))
        z, zsr = sf.read(out, dtype="float32")
        sf.write(out, z[int(max(0.0, pad - 0.05) * zsr):], zsr)
        return out

    def synth(self, text, out_path, best_of=1, seed=42, gap=0.25):
        pieces = []
        with tempfile.TemporaryDirectory() as td:
            for i, sent in enumerate(split(prep(text))):
                best = None
                for j in range(best_of):
                    raw = os.path.join(td, f"p{i}_{j}.wav")
                    self._stage1(sent, seed + 1000 * j, raw)
                    y, sr = librosa.load(self.vc(raw, td), sr=None)
                    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
                    sim = float(embed(self.cam, y16) @ self.target_emb)
                    score = sim + (Q_WEIGHT * self._quality(y16) if best_of > 1 else 0.0)
                    if best is None or score > best[0]:
                        best = (score, y, sr, sim)
                pieces.append(best)
        sr = pieces[0][2]
        sil = np.zeros(int(gap * sr), np.float32)
        audio = np.concatenate(sum([[p[1], sil] for p in pieces], [])[:-1])
        sf.write(out_path, audio, sr)
        return out_path, [round(p[3], 3) for p in pieces]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--best-of", type=int, default=3)
    ap.add_argument("--engine", choices=["bm", "breeze"], default="bm")
    a = ap.parse_args()
    t = time.time()
    s = TwVoice(a.engine)
    print(f"load {time.time() - t:.0f}s", flush=True)
    if a.text.endswith(".json"):
        os.makedirs(a.out, exist_ok=True)
        jobs = [(os.path.join(a.out, f"{k}_final.wav"), v) for k, v in json.load(open(a.text, encoding="utf-8")).items()]
    else:
        jobs = [(a.out, a.text)]
    for out, text in jobs:
        t = time.time()
        p, sc = s.synth(text, out, best_of=a.best_of)
        print(f"{p}  synth {time.time() - t:.1f}s  timbre {sc}", flush=True)
