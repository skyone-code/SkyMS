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

if [ ! -f "/Library/SkyOneCode/pytorch-sm75/env.sh" ]; then
  echo "错误：未找到 PyTorch 适配包 /Library/SkyOneCode/pytorch-sm75，请先从驱动组件发布页安装" >&2
  exit 79
fi

mkdir -p "$RUNTIME"
echo "使用 Python：$PY"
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
# RVC 实时/离线推理：只装云端轻量依赖，torch 来自系统 pytorch-sm75
setup rvc-venv "$REQ/rvc.txt"
RVC_SITE="$RUNTIME/rvc-venv/lib/python3.13/site-packages"
# transformers 通过 importlib.metadata 检查 torch 版本；系统 torch 不在 venv site-packages 内，
# 这里补一个最小 dist-info 元数据桩（不安装任何 torch 文件）。
mkdir -p "$RVC_SITE/torch-2.8.0.dist-info"
cat > "$RVC_SITE/torch-2.8.0.dist-info/METADATA" <<'META'
Metadata-Version: 2.1
Name: torch
Version: 2.8.0a0+gitba56102
META
echo "[rvc-venv] torch 元数据桩已就绪"

# 修正 vector_quantize_pytorch 在当前自编译 PyTorch（无分布式支持）下的导入问题
LYRIC_QF="$RUNTIME/lyric-edit-venv/lib/python3.13/site-packages/vector_quantize_pytorch/lookup_free_quantization.py"
if [ -f "$LYRIC_QF" ] && ! grep -q "_DistNNSafe" "$LYRIC_QF"; then
  "$RUNTIME/lyric-edit-venv/bin/python" - "$LYRIC_QF" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = "from torch.distributed import nn as dist_nn\n"
new = ("try:\n"
       "    from torch.distributed import nn as dist_nn\n"
       "except Exception:\n"
       "    class _DistNNSafe:\n"
       "        @staticmethod\n"
       "        def all_reduce(t):\n"
       "            return t\n"
       "    dist_nn = _DistNNSafe()\n")
if old in s:
    s = s.replace(old, new, 1)
elif "from torch.distributed import nn as dist_nn" not in s:
    sys.exit("未找到预期的 vector_quantize_pytorch 导入语句")
p.write_text(s)
PY
fi
echo "Sky MS 运行依赖安装完成"
