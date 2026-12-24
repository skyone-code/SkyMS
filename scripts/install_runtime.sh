#!/bin/sh
# Sky MS 运行依赖安装/修复脚本：创建两个 venv 并按 requirements 安装依赖
set -eu
DIR="$(cd "$(dirname "$0")" && pwd -P)"
if [ -d "$DIR/requirements" ]; then
  REQ="$DIR/requirements"
elif [ -d "$DIR/../requirements" ]; then
  REQ="$DIR/../requirements"
else
  echo "错误：未找到 requirements 目录" >&2
  exit 81
fi

WS="${SKYMS_WORKSPACE:-$HOME/SkyMS}"
RUNTIME="$WS/resources/runtime"

find_python13() {
  for p in "${SKYMS_PYTHON:-}" \
           "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13" \
           "/usr/local/bin/python3.13" \
           "/opt/homebrew/bin/python3.13" \
           "$(command -v python3.13 2>/dev/null || true)"; do
    [ -n "$p" ] && [ -x "$p" ] || continue
    if "$p" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)' >/dev/null 2>&1; then
      echo "$p"; return 0
    fi
  done
  return 1
}

PY="$(find_python13)" || {
  echo "错误：未找到系统 Python 3.13，请先安装 Python 3.13.x" >&2
  exit 78
}

SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
if [ -z "$SITE" ] || [ ! -f "$SITE/cuda_torch_runtime/env.sh" ] || [ ! -d "$SITE/torch" ]; then
  echo "错误：未找到 PyTorch 2.16 适配运行时（官方 Python 3.13 site-packages/cuda_torch_runtime），请先从驱动组件发布页安装 cuda-torch 2.16.0" >&2
  exit 79
fi

mkdir -p "$RUNTIME"
echo "使用 Python：$PY"
echo "PyTorch：$SITE/torch"
echo "工作区：$WS"

setup() {
  name="$1"; req="$2"
  vdir="$RUNTIME/$name"
  if [ ! -x "$vdir/bin/python" ]; then
    echo "[$name] 创建虚拟环境..."
    "$PY" -m venv "$vdir"
  fi
  echo "[$name] 安装依赖（$(wc -l < "$req" | tr -d ' ') 项）..."
  "$vdir/bin/python" -m pip install --disable-pip-version-check -q --upgrade pip >/dev/null 2>&1 || true
  if ! "$vdir/bin/python" -m pip install --disable-pip-version-check -r "$req"; then
    echo "[$name] 默认源安装失败，使用清华镜像重试..."
    "$vdir/bin/python" -m pip install --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple -r "$req"
  fi
  echo "[$name] 完成"
}

setup svc-venv "$REQ/svc.txt"
setup msst-venv "$REQ/msst.txt"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
export PIP_INDEX_URL
setup lyric-edit-venv "$REQ/lyric_edit.txt"
# RVC 实时/离线推理：只装云端轻量依赖，torch 来自官方 Python site-packages
setup rvc-venv "$REQ/rvc.txt"
RVC_SITE="$RUNTIME/rvc-venv/lib/python3.13/site-packages"
# transformers 通过 importlib.metadata 读取 torch 版本；正式 dist-info 在系统 site-packages，
# 清理旧版临时元数据桩，避免覆盖真实版本号。
rm -rf "$RVC_SITE/torch-2.8.0.dist-info" "$RVC_SITE/torch-2.16.0.dist-info"

# 清理旧版为精简 PyTorch 注入的分布式导入兜底，恢复 vector_quantize_pytorch 原样。
LYRIC_QF="$RUNTIME/lyric-edit-venv/lib/python3.13/site-packages/vector_quantize_pytorch/lookup_free_quantization.py"
if [ -f "$LYRIC_QF" ] && grep -q "_DistNNSafe" "$LYRIC_QF"; then
  "$RUNTIME/lyric-edit-venv/bin/python" - "$LYRIC_QF" <<'PY'
import re, pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
patched = re.compile(
    r"try:\n"
    r"    from torch\.distributed import nn as dist_nn\n"
    r"except Exception:\n"
    r"    class _DistNNSafe:\n"
    r"        @staticmethod\n"
    r"        def all_reduce\(t\):\n"
    r"            return t\n"
    r"    dist_nn = _DistNNSafe\(\)\n"
)
s, n = patched.subn("from torch.distributed import nn as dist_nn\n", s, count=1)
if n == 0:
    sys.exit("未找到预期的 _DistNNSafe 兜底块")
p.write_text(s)
PY
fi
echo "Sky MS 运行依赖安装完成"
