#!/usr/bin/env python3
"""下载 YingMusic-Singer-Plus 改词模型权重到 Sky MS 用户目录。

用法：
  /Users/skyone/SkyMS/resources/runtime/lyric-edit-venv/bin/python scripts/download_lyric_edit_model.py
可选环境变量：
  SKYMS_WORKSPACE   用户工作区（默认 ~/SkyMS）
  HF_ENDPOINT       镜像地址，例如 https://hf-mirror.com
"""
import os
import sys


def main():
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        sys.exit(f"缺少 huggingface_hub，请先运行 scripts/install_runtime.sh：{exc}")

    ws = os.environ.get("SKYMS_WORKSPACE", os.path.expanduser("~/SkyMS"))
    model_dir = os.path.join(ws, "resources", "models", "LyricEdit", "model")
    os.makedirs(os.path.join(model_dir, "ckpts"), exist_ok=True)

    repo = "ASLP-lab/YingMusic-Singer-Plus"
    files = [
        "config.json",
        "model.safetensors",
        "ckpts/MelBandRoformer.ckpt",
        "ckpts/config_vocals_mel_band_roformer_kj.yaml",
    ]
    for name in files:
        print(f"下载 {name} ...", flush=True)
        hf_hub_download(repo_id=repo, filename=name, local_dir=model_dir)
    print(f"模型已就绪：{model_dir}")


if __name__ == "__main__":
    main()