#!/bin/sh
# Sky MS 运行依赖安装/修复脚本：创建各引擎 venv、共享 common-site 并按 requirements 安装依赖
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
COMMON_SITE="$RUNTIME/common-site"
TORCHAUDIO_VERSION="2.8.0"
TORCHAUDIO_COMMIT="6e1c7fe9ff6d82b8665d0a46d859d3357d2ebaaa"
TORCHAUDIO_SHA256="d3eb4095134422415cd74100341fd0cc10d0ddb76d620e3fa9514abeef845e86"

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

install_common_site() {
  echo "[common] 安装跨引擎共享音频依赖..."
  mkdir -p "$COMMON_SITE" "$RUNTIME/cache"

  if [ ! -f "$COMMON_SITE/torchaudio/__init__.py" ]; then
    archive="$RUNTIME/cache/torchaudio-${TORCHAUDIO_VERSION}.tar.gz"
    url="https://codeload.github.com/pytorch/audio/tar.gz/${TORCHAUDIO_COMMIT}"
    need_download=1
    if [ -f "$archive" ]; then
      actual="$(shasum -a 256 "$archive" | awk '{print $1}')"
      [ "$actual" = "$TORCHAUDIO_SHA256" ] && need_download=0
    fi
    if [ "$need_download" = "1" ]; then
      curl -L --fail --retry 3 -o "$archive.tmp" "$url"
      actual="$(shasum -a 256 "$archive.tmp" | awk '{print $1}')"
      if [ "$actual" != "$TORCHAUDIO_SHA256" ]; then
        rm -f "$archive.tmp"
        echo "错误：torchaudio 源码包校验失败：$actual" >&2
        exit 82
      fi
      mv "$archive.tmp" "$archive"
    fi

    tmpdir="$(mktemp -d "$RUNTIME/cache/torchaudio-extract.XXXXXX")"
    tar -xzf "$archive" -C "$tmpdir" --strip-components=1
    rm -rf "$COMMON_SITE/torchaudio" "$COMMON_SITE/torio" "$COMMON_SITE"/torchaudio-*.dist-info
    cp -R "$tmpdir/src/torchaudio" "$COMMON_SITE/torchaudio"
    cp -R "$tmpdir/src/torio" "$COMMON_SITE/torio"
    printf '__version__ = "%s"\n' "$TORCHAUDIO_VERSION" > "$COMMON_SITE/torchaudio/version.py"
    rm -rf "$tmpdir"

    dist="$COMMON_SITE/torchaudio-${TORCHAUDIO_VERSION}.dist-info"
    mkdir -p "$dist"
    cat > "$dist/METADATA" <<EOF
Metadata-Version: 2.1
Name: torchaudio
Version: ${TORCHAUDIO_VERSION}
Summary: Sky MS shared upstream torchaudio Python modules (native extension disabled)
Requires-Dist: torch
EOF
    cat > "$dist/WHEEL" <<'EOF'
Wheel-Version: 1.0
Root-Is-Purelib: true
Generator: SkyMS install_runtime.sh
EOF
    echo "torchaudio" > "$dist/top_level.txt"
  fi

  # 所有带 ABI/大版本约束的依赖均在各引擎 requirements 中固定；这里只补 audiotools 的纯 Python 依赖。
  "$PY" -m pip install --disable-pip-version-check --no-deps \
    --target "$COMMON_SITE" -r "$REQ/common.txt"
  echo "[common] 完成：$COMMON_SITE"
}

cleanup_legacy_stubs() {
  for name in lyric-edit msst; do
    site="$RUNTIME/$name-venv/lib/python3.13/site-packages"
    # 旧版无 dist-info 的 numba 空装饰器会遮蔽官方 wheel，安装前清掉。
    if [ -d "$site/numba" ] && [ ! -d "$site"/numba-*.dist-info ]; then
      rm -rf "$site/numba"
    fi
  done
}

setup() {
  name="$1"; req="$2"
  vdir="$RUNTIME/$name"
  if [ ! -x "$vdir/bin/python" ]; then
    echo "[$name] 创建虚拟环境..."
    "$PY" -m venv "$vdir"
  fi
  echo "[$name] 安装依赖（$(wc -l < "$req" | tr -d ' ') 项）..."
  "$vdir/bin/python" -m pip install --disable-pip-version-check -q --upgrade pip >/dev/null 2>&1 || true
  if ! "$vdir/bin/python" -m pip install --disable-pip-version-check --no-deps -r "$req"; then
    echo "[$name] 默认源安装失败，使用清华镜像重试..."
    "$vdir/bin/python" -m pip install --disable-pip-version-check --no-deps \
      -i https://pypi.tuna.tsinghua.edu.cn/simple -r "$req"
  fi
  echo "[$name] 完成"
}

install_common_site
cleanup_legacy_stubs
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
verify_shared_python() {
  echo "[verify] 各引擎共享 numpy ABI..."
  for name in svc msst lyric-edit rvc; do
    site="$RUNTIME/$name-venv/lib/python3.13/site-packages"
    [ -d "$site" ] || continue
    PYTHONPATH="$COMMON_SITE:$site" "$PY" - <<PY
import numpy as np
assert np.__version__ == "2.3.5", (r"$name", np.__version__, np.__file__)
print(r"$name numpy", np.__version__)
PY
  done

  lyric_site="$RUNTIME/lyric-edit-venv/lib/python3.13/site-packages"
  if [ -d "$lyric_site" ]; then
    echo "[verify] 改词共享 Python 模块..."
    PYTHONPATH="$COMMON_SITE:$lyric_site" "$PY" - <<'PY'
import numpy as np
import torchaudio
import numba
import wandb
import audiotools
import dac

assert np.__version__.startswith("2.3."), np.__version__
assert numba.__version__ == "0.62.1", numba.__version__

@numba.njit(cache=False)
def _sum_sq(x):
    total = 0.0
    for i in range(x.shape[0]):
        total += float(x[i]) * float(x[i])
    return total

assert _sum_sq(np.arange(8, dtype=np.float32)) > 0
print("torchaudio/numba/wandb/audiotools/dac OK")
PY
  fi

  msst_site="$RUNTIME/msst-venv/lib/python3.13/site-packages"
  if [ -d "$msst_site" ]; then
    echo "[verify] MSST 共享 Python 模块..."
    PYTHONPATH="$COMMON_SITE:$msst_site" "$PY" - <<'PY'
import numpy as np
import torchaudio
import numba
import llvmlite

assert np.__version__.startswith("2.3."), np.__version__
assert numba.__version__ == "0.62.1", numba.__version__
assert llvmlite.__version__ == "0.45.1", llvmlite.__version__
print("torchaudio/numba/llvmlite OK")
PY
  fi
}

verify_shared_python
echo "Sky MS 运行依赖安装完成"
