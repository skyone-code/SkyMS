#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sky MS · Tela 配套 Skills 安装器（macOS）

把 App 内置的小肥猴官方 H3 Skills（app-src/tela_skills/<id>）装进本机的
Codex / Claude / WorkBuddy / 豆包 客户端。只使用标准库，兼容 macOS 自带 Python 3.9。
"""
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import sys
import uuid
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "tela_skills"
WORKSPACE = Path(os.path.expanduser(os.environ.get("SKYMS_WORKSPACE") or os.environ.get("MSST_SVC_WORKSPACE") or "~/SkyMS"))
BACKUP_ROOT = WORKSPACE / "config" / "tela-skill-backups"
ARCHIVE_ROOT = WORKSPACE / "archive" / "tela-skills"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")

META = {
    "feihou-auto-drama": ("全自动影视", "漫剧 / 影视", "从故事或小说做真人、二维、三维风格的 AI 影视：剧本分析、角色场景资产、分镜和故事板，交付制作包或 FeiHou 分镜 md"),
    "feihou-digital-human-h3-seedance": ("全能数字人", "数字人", "一张人物图加台词或口播音频，做 H3 / Seedance 数字人分镜和提示词，20 种口播场景"),
    "feihou-h3-motion-ultra": ("动作迁移&人物替换", "动作迁移", "视频换人（长片、一镜到底、短片）或让图里的人做视频里的动作，写好可直接跑的分镜 md"),
    "feihou-dance": ("舞蹈动作迁移", "舞蹈", "舞蹈视频的动作迁移或换人：全身图与脸部特写分工、动态灯光、摄像机跟随"),
    "feihou-mv-storyboard-prompts-plus": ("MV 分镜提示词", "MV", "按歌曲和参考图做 H3 音乐 MV 分镜，中英双语提示词和分镜表"),
    "feihou-auto-refmod-prompt": ("H3 参考生视频提示词", "H3 提示词", "把想法写成 H3 参考图生视频的六段式提示词"),
}


def _skill_name(folder):
    try:
        text = (Path(folder) / "SKILL.md").read_text("utf-8-sig").replace("\r\n", "\n")
    except OSError:
        return ""
    m = re.match(r"\s*---\s*\n(.*?)\n---", text, re.S)
    n = re.search(r"^name\s*:\s*[\"']?([^\"'\n]+?)[\"']?\s*$", m.group(1), re.M) if m else None
    return n.group(1).strip() if n else ""


def version_of(folder):
    folder = Path(folder)
    try:
        v = (folder / "VERSION").read_text("utf-8-sig").strip()
        if v:
            return v
    except OSError:
        pass
    try:
        text = (folder / "SKILL.md").read_text("utf-8-sig").replace("\r\n", "\n")
        m = re.match(r"\s*---\s*\n(.*?)\n---", text, re.S)
        if m:
            v = re.search(r"^\s*version\s*:\s*[\"']?([0-9][0-9.]*)", m.group(1), re.M)
            if v:
                return v.group(1)
    except OSError:
        pass
    return ""


def _parse(v):
    nums = [int(x) for x in re.findall(r"\d+", str(v or ""))[:4]]
    return tuple(nums + [0] * (4 - len(nums)))


def _digest(folder):
    h = hashlib.sha256()
    folder = Path(folder)
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.name in (".DS_Store", "canvas.json") or p.suffix == ".pyc":
            continue
        h.update(p.relative_to(folder).as_posix().encode("utf-8"))
        try:
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        except OSError:
            pass
    return h.hexdigest()


_DIG = {}


def _digest_cached(folder):
    folder = Path(folder)
    try:
        key = (str(folder), max((p.stat().st_mtime for p in folder.rglob("*") if p.is_file()), default=0))
    except OSError:
        return _digest(folder)
    if key not in _DIG:
        _DIG[key] = _digest(folder)
    return _DIG[key]


def bundled():
    out = []
    if not ROOT.is_dir():
        return out
    order = list(META)
    for d in sorted(ROOT.iterdir(), key=lambda x: order.index(x.name) if x.name in order else 99):
        if not d.is_dir() or d.is_symlink() or not NAME_RE.match(d.name) or not (d / "SKILL.md").is_file():
            continue
        title, tag, desc = META.get(d.name, (d.name, "", ""))
        out.append({"id": d.name, "title": title, "tag": tag, "desc": desc, "version": version_of(d), "path": d})
    return out


def _bundle(skill):
    for b in bundled():
        if b["id"] == skill:
            return b
    raise ValueError("App 里没有这个 Skill：" + str(skill))


def targets():
    h = Path.home()
    codex_home = Path(os.environ["CODEX_HOME"]) if os.environ.get("CODEX_HOME") else None
    codex_dirs = [h / ".codex" / "skills", h / ".agents" / "skills"]
    if codex_home and codex_home != h / ".codex":
        codex_dirs.append(codex_home / "skills")
    return [
        {"id": "codex", "label": "Codex", "full": "Codex 命令行 / 桌面版 / IDE 插件",
         "roots": [h / ".codex", h / ".agents", Path("/Applications/Codex.app")] + ([codex_home] if codex_home else []),
         "dirs": codex_dirs},
        {"id": "claude", "label": "Claude", "full": "Claude 桌面版 / Claude Code",
         "roots": [h / ".claude", h / "Library" / "Application Support" / "Claude", Path("/Applications/Claude.app")],
         "dirs": [h / ".claude" / "skills"]},
        {"id": "workbuddy", "label": "WorkBuddy", "full": "WorkBuddy",
         "roots": [h / ".workbuddy", Path("/Applications/WorkBuddy.app")],
         "dirs": [h / ".workbuddy" / "skills"]},
        {"id": "doubao", "label": "豆包", "full": "豆包电脑版 / 豆包工作",
         "roots": [h / "Doubao", Path("/Applications/Doubao.app")],
         "dirs": [h / "Doubao" / "skills"]},
    ]


def _detected(t):
    return any(p.exists() for p in t["roots"]) or any(d.exists() for d in t["dirs"])


def find_installed(t, skill):
    for base in t["dirs"]:
        if not base.is_dir():
            continue
        direct = base / skill
        if (direct / "SKILL.md").is_file():
            return direct
        try:
            for d in base.iterdir():
                if not d.is_dir() or d.name.startswith("."):
                    continue
                if (d / "SKILL.md").is_file():
                    if d.name == skill or _skill_name(d) == skill:
                        return d
                    continue
                for e in d.iterdir():
                    if e.is_dir() and not e.name.startswith(".") and (e / "SKILL.md").is_file():
                        if e.name == skill or _skill_name(e) == skill:
                            return e
        except OSError:
            continue
    return None


def _state(sk, target):
    if target is None:
        return {"state": "missing"}
    cur = version_of(target)
    if _digest_cached(target) == _digest_cached(sk["path"]):
        st = "current"
    elif cur and sk["version"] and _parse(cur) > _parse(sk["version"]):
        st = "newer"
    else:
        st = "outdated"
    return {"state": st, "version": cur, "dir": str(target)}


def status():
    tg = targets()
    rows = []
    for sk in bundled():
        clients = []
        for t in tg:
            row = {"id": t["id"], "label": t["label"], "full": t["full"]}
            if not _detected(t):
                clients.append(dict(row, state="no_client"))
                continue
            clients.append(dict(row, **_state(sk, find_installed(t, sk["id"])), new_dir=str(t["dirs"][0] / sk["id"])))
        rows.append(dict({k: sk[k] for k in ("id", "title", "tag", "desc", "version")},
                         clients=clients, digest=_digest_cached(sk["path"])[:12]))
    return rows


def _target(cid):
    t = next((x for x in targets() if x["id"] == cid), None)
    if not t:
        raise ValueError("不支持的客户端：" + str(cid))
    return t


def _safe(target):
    if target.is_symlink():
        raise ValueError("这个 Skills 文件夹是链接（可能是开发用的同步目录），为了安全没有动它")
    if target.exists() and not target.is_dir():
        raise ValueError("目标路径已存在但不是文件夹：" + str(target))


def install(skill, cid):
    sk = _bundle(skill)
    t = _target(cid)
    if not _detected(t):
        raise ValueError("这台电脑上没找到 %s，请先安装并打开一次它" % t["label"])
    found = find_installed(t, sk["id"])
    target = found if found is not None else t["dirs"][0] / sk["id"]
    _safe(target)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / ("." + sk["id"] + ".installing-" + uuid.uuid4().hex[:8])
    shutil.copytree(str(sk["path"]), str(staging), ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    backup = old = None
    try:
        if target.exists():
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = BACKUP_ROOT / cid / ("%s-%s-%s" % (sk["id"], version_of(target) or "old", stamp))
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(str(target), str(backup))
            old = parent / ("." + sk["id"] + ".old-" + uuid.uuid4().hex[:8])
            os.replace(str(target), str(old))
        os.replace(str(staging), str(target))
    except Exception:
        if old is not None and old.exists() and not target.exists():
            os.replace(str(old), str(target))
        shutil.rmtree(str(staging), ignore_errors=True)
        raise
    if old is not None:
        shutil.rmtree(str(old), ignore_errors=True)
    return {"ok": True, "skill": sk["id"], "title": sk["title"], "client": t["label"], "dir": str(target), "backup": str(backup) if backup else None}


def uninstall(skill, cid):
    sk = _bundle(skill)
    t = _target(cid)
    target = find_installed(t, sk["id"])
    if target is None:
        return {"ok": True, "skill": sk["id"], "removed": False}
    _safe(target)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = BACKUP_ROOT / cid / ("%s-%s-removed-%s" % (sk["id"], version_of(target) or "old", stamp))
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(target), str(backup))
    return {"ok": True, "skill": sk["id"], "title": sk["title"], "client": t["label"], "removed": True, "backup": str(backup)}


def export_zip(skill):
    sk = _bundle(skill)
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    dest = ARCHIVE_ROOT / (sk["id"] + ".zip")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(sk["path"].rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p.name != ".DS_Store":
                z.write(str(p), (Path(sk["id"]) / p.relative_to(sk["path"])).as_posix())
    dest.write_bytes(buf.getvalue())
    return {"ok": True, "skill": sk["id"], "path": str(dest), "size": dest.stat().st_size}


def emit(obj):
    print("@@JSON@@" + json.dumps(obj, ensure_ascii=False), flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    raw = sys.argv[2] if len(sys.argv) > 2 else "{}"
    try:
        a = json.loads(raw) if raw.strip().startswith("{") else {}
    except Exception:
        a = {}
    try:
        if cmd == "list":
            res = {"ok": True, "skills": status(), "scripts_ready": ROOT.is_dir()}
        elif cmd == "install":
            res = install(str(a.get("skill") or ""), str(a.get("client") or ""))
        elif cmd == "uninstall":
            res = uninstall(str(a.get("skill") or ""), str(a.get("client") or ""))
        elif cmd == "export_zip":
            res = export_zip(str(a.get("skill") or ""))
        else:
            raise ValueError("未知命令：" + cmd)
        emit(res)
    except Exception as e:
        emit({"ok": False, "error": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    main()
