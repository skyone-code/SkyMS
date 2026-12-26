"""fairseq.checkpoint_utils stand-in: load a ContentVec / HuBERT checkpoint."""

import pickle
import types

import torch

from fairseq.hubert import HubertModel


class _PermissiveUnpickler(pickle.Unpickler):
    """fairseq checkpoints pickle argparse Namespace / omegaconf objects.

    Nothing outside the plain tensor state dict is needed here, so any class we
    cannot import is replaced by an inert placeholder instead of failing.
    """

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return type(name, (object,), {"__init__": lambda self, *a, **k: None})


class _Task:
    def __init__(self, cfg=None):
        self.cfg = cfg


def load_checkpoint_to_cpu(path):
    shim = types.ModuleType("permissive_pickle")
    shim.Unpickler = _PermissiveUnpickler
    shim.load = pickle.load
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=shim)


def load_model_ensemble_and_task(filenames, arg_overrides=None, task=None,
                                 suffix="", strict=True, **kwargs):
    models, cfgs = [], []
    for fn in filenames:
        ckpt = load_checkpoint_to_cpu(fn)
        cfg = ckpt.get("cfg")
        state = ckpt["model"]
        model = HubertModel.from_state_dict(state, cfg)
        if unexpected := model.load_checkpoint_state(state):
            print(f"[fairseq] 忽略未使用权重 {len(unexpected)} 个")
        model.eval()
        models.append(model)
        cfgs.append(cfg)
    return models, cfgs[0] if cfgs else None, _Task(cfgs[0] if cfgs else None)