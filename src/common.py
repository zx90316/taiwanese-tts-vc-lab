"""Shared paths and speaker-embedding helpers.

Every path can be overridden with an environment variable, so nothing here is tied to one machine:
  SEED_VC_DIR   clone of https://github.com/Plachtaa/seed-vc (v1 code is used)
  BREEZE_DIR    clone of the Breeze TTS 2 inference repo (only needed for --engine breeze)
  WORK_DIR      scratch/output folder (default: <repo>/work)
  SPEAKER_DIR   folder of 2-15 s wav chunks of the target voice (built by make_dataset.py)
  VC_TARGET     Seed-VC target reference wav (built by make_target_clean.py)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED_VC_DIR = os.environ.get("SEED_VC_DIR", os.path.join(ROOT, "third_party", "seed-vc"))
BREEZE_DIR = os.environ.get("BREEZE_DIR", os.path.join(ROOT, "third_party", "breeze-tts"))
WORK_DIR = os.environ.get("WORK_DIR", os.path.join(ROOT, "work"))
SPEAKER_DIR = os.environ.get("SPEAKER_DIR", os.path.join(WORK_DIR, "speaker"))
VC_TARGET = os.environ.get("VC_TARGET", os.path.join(WORK_DIR, "tgt_clean25.wav"))
DATA_DIR = os.path.join(ROOT, "data")


def use_seed_vc():
    """Make Seed-VC's modules importable (it expects to be imported from its own folder)."""
    if SEED_VC_DIR not in sys.path:
        sys.path.insert(0, SEED_VC_DIR)


def load_campplus(device="cpu"):
    """CAM++ speaker encoder (the same one Seed-VC uses for its style embedding)."""
    import torch
    use_seed_vc()
    from modules.campplus.DTDNN import CAMPPlus
    from hf_utils import load_custom_model_from_hf
    cam = CAMPPlus(feat_dim=80, embedding_size=192)
    cam.load_state_dict(torch.load(load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None),
                                   map_location="cpu"))
    return cam.eval().to(device)


def embed(cam, wav16k):
    """L2-normalised CAM++ embedding of a 16 kHz mono float waveform."""
    import torch
    import torchaudio
    with torch.no_grad():
        f = torchaudio.compliance.kaldi.fbank(torch.tensor(wav16k).unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
        dev = next(cam.parameters()).device
        return torch.nn.functional.normalize(cam((f - f.mean(0, keepdim=True)).unsqueeze(0).to(dev)), dim=-1)[0].cpu()


def speaker_centroid(cam, folder=None):
    """Mean embedding of every wav in SPEAKER_DIR: the 'timbre' score of a clip is its cosine to this."""
    import glob
    import librosa
    import torch
    files = sorted(glob.glob(os.path.join(folder or SPEAKER_DIR, "*.wav")))
    if not files:
        raise SystemExit(f"No target-voice chunks in {folder or SPEAKER_DIR}: run make_dataset.py or set SPEAKER_DIR")
    E = torch.stack([embed(cam, librosa.load(p, sr=16000)[0]) for p in files])
    return torch.nn.functional.normalize(E.mean(0), dim=0)
