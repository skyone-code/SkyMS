#!/usr/bin/env python3
"""PyMSS engine bridge for the native macOS Sky MS app.

Uses the MSST model catalog (model_config_zh.json + msst/pretrain + msst/configs)
through PyMSS' MSSeparator API, so no re-download of weights is required.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.expanduser("~/SkyMS")
MSST = os.path.join(ROOT, "engines", "msst")
CATALOG = os.path.join(MSST, "model_config_zh.json")


def emit_progress(pct, label):
    print(f"@@PROGRESS@@{max(0.0, min(100.0, float(pct))):.1f}|{label}", flush=True)


def load_catalog():
    with open(CATALOG, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_model(name, cat, fast=False):
    cps = cat.get("config_paths", {}).get(name) or []
    cfg = cps[1] if (fast and len(cps) > 1) else (cps[0] if cps else "")
    mtype = (cat.get("model_types", {}).get(name) or "auto").strip()
    ckpt = os.path.join(MSST, "pretrain", name)
    if cfg and not os.path.isabs(cfg):
        cfg_path = os.path.join(MSST, cfg)
    else:
        cfg_path = cfg
    return mtype, ckpt, cfg_path


def cmd_run(o):
    from pymss.separator import MSSeparator

    inp = o.get("input", "")
    if not inp or not os.path.exists(inp):
        raise SystemExit(f"输入不存在: {inp}")
    out_dir = o.get("output_dir") or os.path.join(WORKSPACE, "output", "separation", "pymss")
    os.makedirs(out_dir, exist_ok=True)
    model = o.get("model", "")
    cat = load_catalog()
    mtype, ckpt, cfg = resolve_model(model, cat, bool(o.get("fast", False)))
    if not os.path.isfile(ckpt):
        raise SystemExit(f"模型权重不存在: {ckpt}")
    if cfg and not os.path.isfile(cfg):
        raise SystemExit(f"模型配置不存在: {cfg}")
    device = o.get("device", "auto")
    if device == "cpu":
        device = "cpu"
    else:
        device = "cuda" if device in ("auto", "cuda") else device
    use_tta = bool(o.get("tta", False))
    overlap = o.get("overlap")
    iparams = {}
    if overlap not in (None, ""):
        try:
            iparams["overlap_size"] = int(float(overlap))
        except Exception:
            pass
    if o.get("normalize") is not None:
        iparams["normalize"] = bool(o.get("normalize"))

    files = []
    if os.path.isfile(inp):
        files = [inp]
    else:
        exts = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}
        for f in sorted(os.listdir(inp)):
            if os.path.splitext(f)[1].lower() in exts:
                files.append(os.path.join(inp, f))
    total = max(1, len(files))
    emit_progress(2, "加载 PyMSS 模型…")

    state = {"last": 0.0}

    def cb(done, total_sec, message=""):
        try:
            frac = float(done) / float(total_sec) if total_sec else 0.0
        except Exception:
            frac = 0.0
        pct = 5 + frac * 85
        if pct - state["last"] >= 0.5:
            state["last"] = pct
            emit_progress(pct, f"PyMSS 推理 {int(frac * 100)}%")

    sep = MSSeparator(
        model_type=mtype,
        model_path=ckpt,
        config_path=cfg or None,
        device=device,
        output_format="wav",
        use_tta=use_tta,
        store_dirs=out_dir,
        save_as_folder=True,
        audio_params={
            "wav_bit_depth": o.get("bit_depth", "FLOAT"),
            "flac_bit_depth": "PCM_24",
            "mp3_bit_rate": "320k",
            "m4a_bit_rate": "512k",
            "m4a_codec": "aac",
            "m4a_aac_at_quality": 2,
        },
        inference_params=iparams or None,
        progress_callback=cb,
    )
    outputs = []
    try:
        emit_progress(5, "开始 PyMSS 分离…")
        for i, f in enumerate(files):
            base = os.path.splitext(os.path.basename(f))[0]
            emit_progress(5 + i * 90.0 / total, f"PyMSS 分离 {base} ({i + 1}/{total})")
            ok = sep.process_folder(f)
            if not ok:
                raise RuntimeError(f"PyMSS 处理失败: {f}")
            for root, _, names in os.walk(out_dir):
                for n in sorted(names):
                    if n.lower().endswith(".wav"):
                        p = os.path.join(root, n)
                        # Only collect outputs produced for this input stem
                        if n.startswith(base):
                            if p not in outputs:
                                outputs.append(p)
    finally:
        try:
            sep.close()
        except Exception:
            pass
    if not outputs:
        for root, _, names in os.walk(out_dir):
            for n in sorted(names):
                if n.lower().endswith(".wav"):
                    outputs.append(os.path.join(root, n))
    emit_progress(100, "完成")
    print("@@JSON@@" + json.dumps({"outputs": outputs, "output_dir": out_dir}, ensure_ascii=False), flush=True)


def cmd_list(o):
    cat = load_catalog()
    names = []
    for k in ("vocal_models", "kara_models", "reverb_models", "other_models"):
        for n in (cat.get(k) or {}).keys():
            if n not in names:
                names.append(n)
    print("@@JSON@@" + json.dumps({"models": names}, ensure_ascii=False), flush=True)


def main():
    if len(sys.argv) < 2:
        print("usage: pymss_bridge.py run|list <json>", file=sys.stderr)
        sys.exit(2)
    cmd = sys.argv[1]
    raw = sys.argv[2] if len(sys.argv) > 2 else "{}"
    o = json.loads(raw) if raw.strip().startswith("{") else {}
    if cmd == "run":
        cmd_run(o)
    elif cmd == "list":
        cmd_list(o)
    else:
        raise SystemExit("unknown command: " + cmd)


if __name__ == "__main__":
    main()