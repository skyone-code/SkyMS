"""Sky MS 兼容层入口：仅在需要 PyTorch 的命令上加载 torch 补丁。

model_manager.py 与 svc_bridge.py 的列目录命令不需要 torch；
启动包装器会设置 SKYMS_NO_TORCH_BOOT=1 跳过导入，避免每次调用都花 4 秒。
"""
import os

if os.environ.get("SKYMS_NO_TORCH_BOOT") != "1":
    from _skyms_torch_patches import *  # noqa: F401,F403
