#!/bin/sh
# Sky MS 运行依赖安装/修复脚本：创建各引擎 venv、共享 common-site 并按 requirements 安装依赖
#
# 所有下载（torchaudio 源码包 + requirements/wheelhouse.json 中的全部 wheel/sdist）
# 先在 download_assets 阶段统一完成并做 SHA-256 校验，随后各 venv 用
# `pip --no-index --find-links wheelhouse` 离线安装。
# 对 Swift 端输出的进度标记：
#   @@SKYMS_PROGRESS@@ <pct>|<阶段说明>
#   @@SKYMS_BYTES_TOTAL@@ <本次需要下载的总字节数>
#   @@SKYMS_BYTES@@ <已下载字节数>
#   @@SKYMS_INSTALLING@@  （下载阶段结束，进入离线安装阶段）
set -eu
DIR="$(cd "$(dirname "$0")" && pwd -P)"
SELF="$DIR/$(basename "$0")"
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
WHEELHOUSE="$RUNTIME/cache/wheelhouse"
WHEELHOUSE_JSON="$REQ/wheelhouse.json"
TORCHAUDIO_VERSION="2.8.0"
TORCHAUDIO_COMMIT="6e1c7fe9ff6d82b8665d0a46d859d3357d2ebaaa"
TORCHAUDIO_SHA256="d3eb4095134422415cd74100341fd0cc10d0ddb76d620e3fa9514abeef845e86"
TORCHAUDIO_SIZE="4510861"
TORCHAUDIO_ARCHIVE="$RUNTIME/cache/torchaudio-${TORCHAUDIO_VERSION}.tar.gz"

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

progress() {
  printf '@@SKYMS_PROGRESS@@ %s|%s\n' "$1" "$2"
}

SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
TORCH_RUNTIME_VERSION=""
if [ -n "$SITE" ] && [ -f "$SITE/cuda_torch_runtime/VERSION" ]; then
  TORCH_RUNTIME_VERSION="$(awk -F': ' '/^version:/ {print $2; exit}' "$SITE/cuda_torch_runtime/VERSION" | tr -d '[:space:]')"
fi
if [ -z "$SITE" ] || [ ! -f "$SITE/cuda_torch_runtime/env.sh" ] || [ ! -d "$SITE/torch" ] || [ "$TORCH_RUNTIME_VERSION" != "2.16.0" ]; then
  echo "错误：未找到版本完全匹配的 cuda-torch 2.16.0（当前：${TORCH_RUNTIME_VERSION:-缺失}），请使用环境页一键修复安装固定版本" >&2
  exit 79
fi

mkdir -p "$RUNTIME" "$RUNTIME/cache" "$COMMON_SITE"
progress 5 "Python 与 PyTorch 检查通过，准备运行目录"
echo "使用 Python：$PY"
echo "PyTorch：$SITE/torch"
echo "工作区：$WS"

# 下载阶段：按本地缓存缺失量下载 torchaudio 源码包与 wheelhouse 全部文件。
# 已存在且大小/SHA-256 一致的文件直接跳过，不计入本次下载总量。
download_assets() {
  if [ ! -f "$WHEELHOUSE_JSON" ]; then
    echo "[download] 未找到 wheelhouse.json，跳过预下载，改用在线 pip"
    return 0
  fi
  SKYMS_RUNTIME="$RUNTIME" \
  SKYMS_REQ="$REQ" \
  SKYMS_COMMON_SITE="$COMMON_SITE" \
  SKYMS_TA_ARCHIVE="$TORCHAUDIO_ARCHIVE" \
  SKYMS_TA_URL="https://codeload.github.com/pytorch/audio/tar.gz/${TORCHAUDIO_COMMIT}" \
  SKYMS_TA_SHA256="$TORCHAUDIO_SHA256" \
  SKYMS_TA_SIZE="$TORCHAUDIO_SIZE" \
  "$PY" - <<'PY'
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request

runtime = os.environ["SKYMS_RUNTIME"]
req = os.environ["SKYMS_REQ"]
common_site = os.environ["SKYMS_COMMON_SITE"]
ta_archive = os.environ["SKYMS_TA_ARCHIVE"]
ta_url = os.environ["SKYMS_TA_URL"]
ta_sha = os.environ["SKYMS_TA_SHA256"]
ta_size = int(os.environ["SKYMS_TA_SIZE"])
manifest_path = os.path.join(req, "wheelhouse.json")
wheelhouse = os.path.join(runtime, "cache", "wheelhouse")


def out(marker, payload=""):
    text = "@@%s@@" % marker
    if payload != "":
        text += " " + str(payload)
    print(text, flush=True)


def ssl_context():
    try:
        from pip._vendor import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


CTX = ssl_context()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def valid(path, sha, size):
    try:
        if size and os.path.getsize(path) != size:
            return False
        return sha256_of(path) == sha
    except OSError:
        return False


def candidate_urls(url):
    urls = []
    parsed = urllib.parse.urlsplit(url)
    if parsed.netloc == "files.pythonhosted.org":
        urls.append("https://mirrors.aliyun.com/pypi" + parsed.path)
        urls.append("https://mirrors.huaweicloud.com/repository/pypi" + parsed.path)
    urls.append(url)
    return urls


try:
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
except Exception as exc:
    sys.stderr.write("无法读取 %s：%s\n" % (manifest_path, exc))
    sys.exit(83)

out("SKYMS_PROGRESS", "0|正在校验本地依赖缓存")
tasks = []

if not os.path.exists(os.path.join(common_site, "torchaudio", "__init__.py")):
    if not valid(ta_archive, ta_sha, ta_size):
        tasks.append({
            "label": "torchaudio 源码包",
            "path": ta_archive,
            "urls": [ta_url],
            "sha": ta_sha,
            "size": ta_size,
        })

os.makedirs(wheelhouse, exist_ok=True)
for entry in manifest.get("files", []):
    dest = os.path.join(wheelhouse, entry["filename"])
    if valid(dest, entry["sha256"], entry.get("size", 0)):
        continue
    tasks.append({
        "label": entry["filename"],
        "path": dest,
        "urls": candidate_urls(entry["url"]),
        "sha": entry["sha256"],
        "size": entry.get("size", 0),
    })

total = sum(task["size"] for task in tasks)
out("SKYMS_BYTES_TOTAL", total)
out("SKYMS_BYTES", 0)
if not tasks:
    print("[download] 本地依赖缓存完整，无需下载", flush=True)
    sys.exit(0)

print("[download] 需要下载 %d 个文件，共 %.1f MB" % (len(tasks), total / 1048576.0), flush=True)

completed = 0
last_emit = 0.0
written = 0


def report_bytes(force=False):
    global last_emit
    now = time.time()
    if force or now - last_emit >= 0.2:
        out("SKYMS_BYTES", completed + written)
        last_emit = now


class BadDownload(Exception):
    pass


for index, task in enumerate(tasks, 1):
    out("SKYMS_PROGRESS", "0|正在下载 Python 依赖（%d/%d）：%s" % (index, len(tasks), task["label"]))
    part = task["path"] + ".part"
    ok = False
    errors = []
    for url in task["urls"]:
        for attempt in range(2):
            written = 0
            try:
                os.makedirs(os.path.dirname(task["path"]), exist_ok=True)
                offset = os.path.getsize(part) if os.path.exists(part) else 0
                if task["size"] and offset > task["size"]:
                    os.remove(part)
                    offset = 0
                if task["size"] and offset == task["size"]:
                    if sha256_of(part) == task["sha"]:
                        os.replace(part, task["path"])
                        ok = True
                        break
                    os.remove(part)
                    offset = 0
                headers = {"User-Agent": "SkyMS/1.0"}
                if offset:
                    headers["Range"] = "bytes=%d-" % offset
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=60, context=CTX) as response:
                    if offset and response.status != 206:
                        offset = 0
                    written = offset
                    mode = "ab" if offset else "wb"
                    with open(part, mode) as fh:
                        while True:
                            chunk = response.read(256 * 1024)
                            if not chunk:
                                break
                            fh.write(chunk)
                            written += len(chunk)
                            report_bytes()
                actual_size = os.path.getsize(part)
                if task["size"] and actual_size != task["size"]:
                    raise BadDownload("大小不符：%d != %d" % (actual_size, task["size"]))
                if sha256_of(part) != task["sha"]:
                    raise BadDownload("SHA-256 校验失败")
                os.replace(part, task["path"])
                ok = True
                break
            except Exception as exc:
                errors.append("%s：%s" % (url, exc))
                sys.stderr.write("下载失败（%s）：%s\n" % (url, exc))
                if isinstance(exc, BadDownload):
                    try:
                        os.remove(part)
                    except OSError:
                        pass
                # 网络中断保留 .part，下次尝试用 Range 续传
                written = 0
                if not isinstance(exc, BadDownload) and attempt == 0:
                    time.sleep(1)
        if ok:
            break
    if not ok:
        sys.stderr.write("错误：%s 下载失败，请检查网络后重试（已尝试：%s）\n" % (task["label"], "；".join(errors[-2:])))
        sys.exit(84)
    completed += task["size"]
    written = 0
    report_bytes(force=True)

out("SKYMS_BYTES", completed)
print("[download] 全部依赖下载并校验完成", flush=True)
PY
}

download_assets
python_installed=0
if [ -f "$WHEELHOUSE_JSON" ] && [ -d "$WHEELHOUSE" ]; then
  python_installed=1
fi
progress 8 "依赖下载阶段结束，开始离线安装"
printf '@@SKYMS_INSTALLING@@\n'

pip_install() {
  py="$1"; shift
  if [ "$python_installed" = "1" ]; then
    "$py" -m pip install --disable-pip-version-check --no-deps --no-index --find-links "$WHEELHOUSE" "$@"
  else
    "$py" -m pip install --disable-pip-version-check --no-deps "$@" -i "${PIP_INDEX_URL:-https://pypi.org/simple}"
  fi
}

install_common_site() {
  progress 10 "安装跨引擎共享音频依赖"
  echo "[common] 安装跨引擎共享音频依赖..."
  mkdir -p "$COMMON_SITE" "$RUNTIME/cache"

  if [ ! -f "$COMMON_SITE/torchaudio/__init__.py" ]; then
    archive="$TORCHAUDIO_ARCHIVE"
    if [ ! -f "$archive" ]; then
      echo "错误：缺少 torchaudio 源码包缓存：$archive" >&2
      exit 82
    fi
    actual="$(shasum -a 256 "$archive" | awk '{print $1}')"
    if [ "$actual" != "$TORCHAUDIO_SHA256" ]; then
      echo "错误：torchaudio 源码包校验失败：$actual" >&2
      exit 82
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
  pip_install "$PY" --target "$COMMON_SITE" -r "$REQ/common.txt"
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
  pip_install "$vdir/bin/python" -r "$req"
  echo "[$name] 完成"
}

install_common_site
progress 22 "共享依赖安装完成，清理旧版兼容桩"
cleanup_legacy_stubs
progress 30 "安装 So-VITS-SVC 依赖"
setup svc-venv "$REQ/svc.txt"
progress 48 "安装 MSST 依赖"
setup msst-venv "$REQ/msst.txt"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
export PIP_INDEX_URL
progress 64 "安装改词引擎依赖"
setup lyric-edit-venv "$REQ/lyric_edit.txt"
# RVC 实时/离线推理：只装云端轻量依赖，torch 来自官方 Python site-packages
progress 80 "安装 RVC 依赖"
setup rvc-venv "$REQ/rvc.txt"
progress 92 "校验共享 Python 模块与 ABI"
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

{
  for requirement in common lyric_edit msst rvc svc; do
    cat "$REQ/$requirement.txt"
  done
  [ -f "$SELF" ] || { echo "找不到脚本自身: $SELF" >&2; exit 1; }
  cat "$SELF"
} | shasum -a 256 | awk '{print $1}' > "$RUNTIME/.requirements-fingerprint"

progress 100 "Sky MS 运行依赖安装完成"
echo "Sky MS 运行依赖安装完成"