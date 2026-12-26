#!/bin/sh
# Sky MS 各引擎包装器共享的 Python/PyTorch/runtime 路径解析。
# 由同目录的引擎脚本 source，不直接执行。

skyms_workspace() {
  printf '%s\n' "${SKYMS_WORKSPACE:-${MSST_SVC_WORKSPACE:-$HOME/SkyMS}}"
}

skyms_runtime_dir() {
  printf '%s/resources/runtime\n' "$(skyms_workspace)"
}

skyms_find_python13() {
  for p in "${SKYMS_PYTHON:-${MSST_SVC_PYTHON:-}}" \
           "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13" \
           "/usr/local/bin/python3.13" \
           "/opt/homebrew/bin/python3.13" \
           "$(command -v python3.13 2>/dev/null)"; do
    [ -n "$p" ] && [ -x "$p" ] || continue
    if "$p" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)' >/dev/null 2>&1; then
      printf '%s\n' "$p"
      return 0
    fi
  done
  return 1
}

skyms_load_torch_env() {
  py="$1"
  torch_home="${SKYMS_PYTORCH_HOME:-${MSST_PYTORCH_HOME:-}}"
  if [ -n "$torch_home" ]; then
    if [ ! -f "$torch_home/env.sh" ]; then
      echo "错误：未找到系统 PyTorch 环境：$torch_home/env.sh" >&2
      return 79
    fi
    # shellcheck disable=SC1090
    . "$torch_home/env.sh"
    return 0
  fi

  site="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
  if [ -n "$site" ] && [ -f "$site/cuda_torch_runtime/env.sh" ] && [ -d "$site/torch" ]; then
    # shellcheck disable=SC1090
    . "$site/cuda_torch_runtime/env.sh"
    return 0
  fi

  echo "错误：未找到 PyTorch 运行时（官方 Python site-packages/cuda_torch_runtime/env.sh）" >&2
  return 79
}

skyms_venv_site() {
  runtime="$1"
  name="$2"
  printf '%s/%s-venv/lib/python3.13/site-packages\n' "$runtime" "$name"
}

skyms_resource_dir() {
  script_dir="$1"
  if [ -d "$script_dir/engines" ]; then
    printf '%s\n' "$script_dir"
  else
    printf '%s\n' "$script_dir/.."
  fi
}

skyms_require_dir() {
  dir="$1"
  message="$2"
  code="${3:-80}"
  if [ ! -d "$dir" ]; then
    echo "$message" >&2
    exit "$code"
  fi
}

skyms_export_certifi() {
  site="$1"
  if [ -f "$site/certifi/cacert.pem" ]; then
    export SSL_CERT_FILE="$site/certifi/cacert.pem"
  fi
}
