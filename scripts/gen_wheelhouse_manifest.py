#!/usr/bin/env python3
"""生成 requirements/wheelhouse.json：为所有锁定依赖解析 macOS x86_64 / cp313 下载文件。

清单用于环境页「一键修复环境」：
- Swift 端据此提前得到 pip 依赖的真实下载总字节数，汇总进同一个进度条；
- install_runtime.sh 据此把 wheel/sdist 下载到共享 wheelhouse 并做 SHA-256 校验。
"""
import concurrent.futures
import glob
import json
import os
import re
import ssl
import sys
import urllib.request

from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQ = os.path.join(ROOT, "requirements")
OUT = os.path.join(REQ, "wheelhouse.json")

# 额外构建依赖：用 --no-build-isolation 离线构建源码包时需要
EXTRA_BUILD_PINS = {
    "wheel": None,  # 取 PyPI 最新兼容版本
}


def ssl_context():
    try:
        from pip._vendor import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            return ssl.create_default_context()


def load_pins():
    pins = {}
    for path in sorted(glob.glob(os.path.join(REQ, "*.txt"))):
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.split("#", 1)[0].strip()
                if not line or line.startswith("-"):
                    continue
                line = line.split(";", 1)[0].strip()
                m = re.match(
                    r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([A-Za-z0-9][A-Za-z0-9._+!-]*)",
                    line,
                )
                if not m:
                    raise SystemExit(f"无法解析锁定行（{os.path.basename(path)}）：{line}")
                pins[(canonicalize_name(m.group(1)), m.group(2))] = True
    return sorted(pins)


def fetch_json(url, ctx):
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "SkyMS-manifest"})
    with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
        return json.load(resp)


def resolve(ctx, item):
    pkg, ver = item
    if ver is None:
        data = fetch_json(f"https://pypi.org/pypi/{pkg}/json", ctx)
        ver = data["info"]["version"]
    data = fetch_json(f"https://pypi.org/pypi/{pkg}/{ver}/json", ctx)
    files = data.get("urls", [])
    tag_rank = {t: i for i, t in enumerate(sys_tags())}
    wheels = []
    for f in files:
        if f.get("packagetype") != "bdist_wheel":
            continue
        try:
            tags = parse_wheel_filename(f["filename"])[3]
            ranks = [tag_rank[t] for t in tags if t in tag_rank]
        except Exception:
            continue
        if ranks:
            wheels.append((min(ranks), f))
    if wheels:
        chosen = sorted(wheels, key=lambda x: x[0])[0][1]
        kind = "wheel"
    else:
        sdists = [f for f in files if f.get("packagetype") == "sdist"]
        if not sdists:
            raise SystemExit(f"没有可用文件：{pkg}=={ver}")
        chosen = sdists[0]
        kind = "sdist"
    return {
        "name": pkg,
        "version": ver,
        "filename": chosen["filename"],
        "url": chosen["url"],
        "sha256": chosen["digests"]["sha256"],
        "size": int(chosen["size"]),
        "kind": kind,
    }


def main():
    pins = load_pins()
    for pkg, ver in EXTRA_BUILD_PINS.items():
        pins.append((canonicalize_name(pkg), ver))
    pins = sorted(set(pins))
    ctx = ssl_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        files = list(pool.map(lambda it: resolve(ctx, it), pins))
    files.sort(key=lambda f: f["filename"])
    total = sum(f["size"] for f in files)
    manifest = {
        "schema": 1,
        "platform": "macosx_x86_64_cp313",
        "total_size": total,
        "file_count": len(files),
        "files": files,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"wrote {OUT}: {len(files)} files, {total} bytes ({total / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    sys.exit(main())