"""torchaudio.transforms shim (Resample only)."""

from torch import nn

from . import functional


class Resample(nn.Module):
    def __init__(self, orig_freq, new_freq, lowpass_filter_width=6,
                 rolloff=0.99, resampling_method="sinc_interp_hann", beta=None, dtype=None):
        super().__init__()
        self.orig_freq = int(orig_freq)
        self.new_freq = int(new_freq)
        self.lowpass_filter_width = lowpass_filter_width
        self.rolloff = rolloff
        self.resampling_method = resampling_method
        self.beta = beta
        self.dtype = dtype

    def forward(self, waveform):
        return functional.resample(waveform, self.orig_freq, self.new_freq,
                                   self.lowpass_filter_width, self.rolloff,
                                   self.resampling_method, self.beta)

    def extra_repr(self):
        return f"orig_freq={self.orig_freq}, new_freq={self.new_freq}"