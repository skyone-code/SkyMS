"""Minimal `torchaudio` replacement for the macOS/CPU side of so-vits-svc.

Only what the CLI inference path touches is implemented:
  torchaudio.load / save / info / set_audio_backend
  torchaudio.transforms.Resample  (backed by soxr, VHQ)
  torchaudio.functional.resample
"""

import numpy as np
import soundfile as sf
import soxr
import torch
from torch import nn

from . import functional  # noqa: F401  (re-exported as torchaudio.functional)
from . import transforms  # noqa: F401  (re-exported as torchaudio.transforms)

_backend = "soundfile"


def set_audio_backend(backend):
    global _backend
    _backend = backend


def get_audio_backend():
    return _backend


def list_audio_backends():
    return ["soundfile"]


def load(filepath, frame_offset=0, num_frames=-1, normalize=True,
         channels_first=True, **kwargs):
    data, sr = sf.read(filepath, dtype="float64", always_2d=True,
                       start=int(frame_offset),
                       frames=-1 if num_frames in (-1, None) else int(num_frames))
    wav = torch.from_numpy(np.ascontiguousarray(data.T)).to(torch.float32)
    if not normalize:
        wav = wav * 32768.0
    if not channels_first:
        wav = wav.transpose(0, 1)
    return wav, sr


def save(filepath, src, sample_rate, **kwargs):
    data = src.detach().cpu().numpy()
    if data.ndim == 1:
        data = data[None, :]
    sf.write(filepath, data.T, int(sample_rate))


def info(filepath, **kwargs):
    return sf.info(filepath)


__all__ = ["load", "save", "info", "set_audio_backend", "get_audio_backend",
           "list_audio_backends", "transforms", "functional"]