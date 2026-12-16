#!/bin/bash
# 双击本文件即可启动 MSST-GUI（macOS 版）
cd "$(dirname "$0")" || exit 1

chmod +x ./SkyMS-Python 2>/dev/null

printf '\033]0;MSST-GUI\007'
echo "MSST-GUI 1.3.0 (macOS / Hackintosh CUDA)"
echo "工作目录: $(pwd)"
echo "----------------------------------------"

exec ./SkyMS-Python msst_gui_zh.py
