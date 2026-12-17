# Minimal numba stub for librosa on platforms without llvmlite (x86_64 macOS).
# Identity decorators only: librosa's inference path (load via soxr, filters.mel)
# never executes compiled numba kernels; the decorators just pass functions through.
def jit(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    def deco(f):
        return f
    return deco

def _identity_deco(*args, **kwargs):
    def deco(f):
        return f
    return deco

guvectorize = _identity_deco
vectorize = _identity_deco
stencil = _identity_deco
