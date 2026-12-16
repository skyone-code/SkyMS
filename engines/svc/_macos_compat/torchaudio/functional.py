"""torchaudio.functional shim (resampling only)."""

import numpy as np
import soxr
import torch


def _resample_np(x_last_first, orig_freq, new_freq):
    """x: (channels, time) float32 numpy -> resampled (channels, time)."""
    out = [soxr.resample(ch, orig_freq, new_freq, quality="VHQ") for ch in x_last_first]
    return np.stack(out, axis=0).astype(np.float32, copy=False)


def resample(waveform, orig_freq, new_freq, lowpass_filter_width=6,
             rolloff=0.99, resampling_method="sinc_interp_hann", beta=None, **kwargs):
    """Drop-in for torchaudio.functional.resample, computed with soxr (VHQ).

    Returns a tensor with the same shape/dtype/device, resampling the last dim.
    """
    if orig_freq == new_freq:
        return waveform
    device, dtype = waveform.device, waveform.dtype
    shape = waveform.shape
    arr = waveform.detach().to("cpu", torch.float32).reshape(-1, shape[-1]).numpy()
    out = _resample_np(arr, int(orig_freq), int(new_freq))
    t = torch.from_numpy(out).reshape(*shape[:-1], out.shape[-1])
    return t.to(device=device, dtype=dtype)