"""Minimal wandb stub: inference does not use experiment tracking."""
class _Run:
    def log(self, *a, **k): pass
    def finish(self, *a, **k): pass
def init(*a, **k): return _Run()
def login(*a, **k): return True
def log(*a, **k): pass
def finish(*a, **k): pass
def __getattr__(name):
    return lambda *a, **k: None
