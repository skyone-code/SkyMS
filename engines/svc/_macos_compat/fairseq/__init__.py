"""Drop-in replacement for the tiny slice of `fairseq` that so-vits-svc uses.

so-vits-svc only needs ContentVec / HuBERT feature extraction, which is loaded
through `fairseq.checkpoint_utils.load_model_ensemble_and_task`. fairseq itself
cannot be installed on this environment (Python 3.13 + numpy 2 + no Cython
build), so we provide the same call surface backed by a self-contained
implementation of the checkpoint's architecture.
"""

__version__ = "0.12.2+skyms-inference"