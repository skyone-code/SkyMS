#!/usr/bin/env python3
"""Model catalog / import / export / delete helper for Sky MS.

All paths are resolved from this script's location so the app package can be
moved as a whole without editing hard-coded desktop paths.
"""
import glob
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MSST = os.path.join(ROOT, "engines", "msst")
SVC = os.path.join(ROOT, "engines", "svc")
MSST_PRETRAIN = os.path.join(MSST, "pretrain")
MSST_CONFIGS = os.path.join(MSST, "configs")
MSST_ZH = os.path.join(MSST, "model_config_zh.json")
MSST_EN = os.path.join(MSST, "model_config_en.json")
SVC_MODELS = os.path.join(SVC, "models")
SVC_DIFF = os.path.join(SVC_MODELS, "diffusion")
SVC_PRETRAIN = os.path.join(SVC, "pretrain")
SVC_TRAIN_PRETRAIN = os.path.join(SVC, "pre_trained_model")
WORKSPACE = os.path.expanduser("~/SkyMS")
MODELS_ROOT = os.path.join(WORKSPACE, "resources", "models")
MIRROR_CONFIG_PATH = os.path.join(WORKSPACE, "config", "mirrors.json")
PYMSS_MODELS = os.path.join(MODELS_ROOT, "PyMSS")
MSST_REPO_CACHE = os.path.join(MODELS_ROOT, "msst_webui_models.json")
MSST_REPO_URLS = [
    "https://raw.githubusercontent.com/SUC-DriverOld/MSST-WebUI/main/data_backup/models_info.json",
    "https://cdn.jsdelivr.net/gh/SUC-DriverOld/MSST-WebUI@main/data_backup/models_info.json",
]
MSST_CONFIG_URL_BASE = "https://raw.githubusercontent.com/SUC-DriverOld/MSST-WebUI/main/configs_backup/"
MSST_CONFIG_URL_BASES = [
    MSST_CONFIG_URL_BASE,
    "https://cdn.jsdelivr.net/gh/SUC-DriverOld/MSST-WebUI@main/configs_backup/",
]
HF_MIRROR = "https://hf-mirror.com/"
PYMSS_CATALOG_CANDIDATES = [
    os.path.join(SVC, ".venv", "lib", "python3.13", "site-packages", "pymss", "resources", "model_catalog.json"),
    os.path.join(WORKSPACE, "resources", "runtime", "svc-venv", "lib", "python3.13", "site-packages", "pymss", "resources", "model_catalog.json"),
]

# 改词引擎模型（不随 App 打包，统一放到 ~/SkyMS/resources/models/LyricEdit）
LYRIC_ROOT = os.path.join(MODELS_ROOT, "LyricEdit")
LYRIC_MODEL = os.path.join(LYRIC_ROOT, "model")
LYRIC_G2P = os.path.join(LYRIC_ROOT, "g2p")
HF_LYRIC_BASE = "https://huggingface.co/ASLP-lab/YingMusic-Singer-Plus/resolve/main/"
HF_LYRIC_MIRROR = "https://hf-mirror.com/ASLP-lab/YingMusic-Singer-Plus/resolve/main/"
GH_LYRIC_BASE = "https://raw.githubusercontent.com/ASLP-lab/YingMusic-Singer-Plus/main/"
GH_LYRIC_MIRROR = "https://cdn.jsdelivr.net/gh/ASLP-lab/YingMusic-Singer-Plus@main/"
LYRIC_G2P_SRC = "src/YingMusicSinger/utils/f5_tts/g2p/sources/"


MODELSCOPE_LYRIC_BASE = "https://www.modelscope.cn/models/ASLP-lab/YingMusic-Singer-Plus/resolve/master/"


def _lyric_file(rel, size, base_a, base_b, ms_base=None):
    urls = []
    if ms_base:
        urls.append(ms_base + rel)
    urls.extend([base_a + rel, base_b + rel])
    return {
        "rel": rel,
        "size": int(size),
        "urls": urls,
    }


LYRIC_CATALOG = [
    {
        "id": "main",
        "name": "YingMusic-Singer-Plus（改词主模型）",
        "category": "改词模型",
        "category_label": "必装",
        "desc": "旋律人声 + 新歌词 → 保留旋律重唱；同一目录下同时包含人声/伴奏分离权重。",
        "required": True,
        "dir": "model",
        "files": [
            _lyric_file("config.json", 209, HF_LYRIC_MIRROR, HF_LYRIC_BASE, MODELSCOPE_LYRIC_BASE),
            _lyric_file("model.safetensors", 2910134776, HF_LYRIC_MIRROR, HF_LYRIC_BASE, MODELSCOPE_LYRIC_BASE),
            _lyric_file("ckpts/MelBandRoformer.ckpt", 913106900, HF_LYRIC_MIRROR, HF_LYRIC_BASE, MODELSCOPE_LYRIC_BASE),
            _lyric_file("ckpts/config_vocals_mel_band_roformer_kj.yaml", 1721, HF_LYRIC_MIRROR, HF_LYRIC_BASE, MODELSCOPE_LYRIC_BASE),
        ],
    },
    {
        "id": "g2p",
        "name": "中文 G2P 多音字资源",
        "category": "改词模型",
        "category_label": "必装",
        "desc": "中文歌词多音字与词典资源（poly_bert ONNX + 中文词库），改词和歌词对齐时使用。",
        "required": True,
        "dir": "g2p",
        "files": [
            _lyric_file("g2p_chinese_model/config.json", 18485, GH_LYRIC_MIRROR, GH_LYRIC_BASE),
            _lyric_file("g2p_chinese_model/poly_bert_model.onnx", 76583333, GH_LYRIC_MIRROR, GH_LYRIC_BASE),
            _lyric_file("g2p_chinese_model/polychar.txt", 636, GH_LYRIC_MIRROR, GH_LYRIC_BASE),
            _lyric_file("g2p_chinese_model/polydict_r.json", 7428, GH_LYRIC_MIRROR, GH_LYRIC_BASE),
            _lyric_file("g2p_chinese_model/polydict.json", 8210, GH_LYRIC_MIRROR, GH_LYRIC_BASE),
            _lyric_file("g2p_chinese_model/vocab.txt", 109540, GH_LYRIC_MIRROR, GH_LYRIC_BASE),
            _lyric_file("chinese_lexicon.txt", 14779443, GH_LYRIC_MIRROR, GH_LYRIC_BASE),
        ],
    },
]
LYRIC_BY_ID = {x["id"]: x for x in LYRIC_CATALOG}
# 旧版 G2P 文件在引擎目录中的位置；首次使用旧布局时会自动搬到用户模型目录
LYRIC_LEGACY_G2P = os.path.join(
    ROOT, "engines", "lyric_edit", "src", "YingMusicSinger", "utils", "f5_tts", "g2p", "sources"
)

CATS = [
    ("vocal", "vocal_models", "人声分离"),
    ("kara", "kara_models", "和声分离"),
    ("reverb", "reverb_models", "混响分离"),
    ("other", "other_models", "其他模型"),
]
CAT_IDS = {c[0] for c in CATS}
CAT_KEYS = {c[0]: c[1] for c in CATS}


def read_json(path, fallback=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {} if fallback is None else fallback


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def fsize(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def unique_path(directory, name):
    base, ext = os.path.splitext(name)
    cand = os.path.join(directory, name)
    i = 2
    while os.path.exists(cand):
        cand = os.path.join(directory, f"{base}_{i}{ext}")
        i += 1
    return cand


def trash_file(path):
    """Move a file to ~/.Trash so deletion is recoverable."""
    if not path or not os.path.isfile(path):
        return
    trash = os.path.expanduser("~/.Trash")
    os.makedirs(trash, exist_ok=True)
    target = unique_path(trash, os.path.basename(path))
    try:
        shutil.move(path, target)
    except Exception:
        os.remove(path)


def ensure_parent(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def all_referenced_configs(zh, en):
    refs = set()
    for obj in (zh, en):
        for _, key, _ in CATS:
            for m in (obj.get(key) or {}):
                if m == "None":
                    continue
                for p in (obj.get("config_paths", {}).get(m) or []):
                    refs.add(os.path.normpath(os.path.join(MSST, p)))
    return refs


def _norm_stem(name):
    stem = os.path.splitext(os.path.basename(str(name or "")))[0].strip().lower()
    if stem.startswith("model_"):
        stem = stem[6:]
    return stem


def _msst_weight_index():
    idx = {}
    if os.path.isdir(MSST_PRETRAIN):
        for fn in os.listdir(MSST_PRETRAIN):
            if fn.lower().endswith((".ckpt", ".chpt", ".pth", ".th", ".pt")):
                idx.setdefault(_norm_stem(fn), fn)
    return idx


def _shared_msst_file(entry, idx=None):
    idx = idx if idx is not None else _msst_weight_index()
    names = [entry.get("name", "")] + list(entry.get("aliases") or [])
    rel = entry.get("relpath", "")
    if rel:
        names.append(os.path.basename(rel))
    for n in names:
        hit = idx.get(_norm_stem(n))
        if hit:
            return hit
    return ""


def pymss_catalog_path():
    for p in PYMSS_CATALOG_CANDIDATES:
        if os.path.isfile(p):
            return p
    pats = [
        os.path.join(SVC, ".venv", "lib", "python*", "site-packages", "pymss", "resources", "model_catalog.json"),
        os.path.join(WORKSPACE, "resources", "runtime", "*", "lib", "python*", "site-packages", "pymss", "resources", "model_catalog.json"),
    ]
    for pat in pats:
        for p in glob.glob(pat):
            if os.path.isfile(p):
                return p
    return ""


def load_pymss_catalog():
    p = pymss_catalog_path()
    if not p:
        return []
    d = read_json(p, {})
    models = d.get("models") if isinstance(d, dict) else d
    return models if isinstance(models, list) else []


def pymss_list():
    models = load_pymss_catalog()
    idx = _msst_weight_index()
    rows = []
    for m in models:
        name = str(m.get("name") or "").strip()
        if not name:
            continue
        relpath = str(m.get("relpath") or "")
        local_path = os.path.join(PYMSS_MODELS, relpath) if relpath else os.path.join(PYMSS_MODELS, name)
        shared_name = _shared_msst_file(m, idx)
        local_exists = os.path.exists(local_path)
        shared_exists = bool(shared_name)
        installed = local_exists or shared_exists
        path = local_path if local_exists else (os.path.join(MSST_PRETRAIN, shared_name) if shared_exists else local_path)
        cat_parts = [str(m.get("primary_category_cn") or "").strip(), str(m.get("secondary_category_cn") or "").strip()]
        cat_cn = " / ".join([x for x in cat_parts if x])
        if not cat_cn:
            cat_cn = str(m.get("primary_category") or "其他")
        rows.append({
            "id": "pymss:" + name,
            "engine": "pymss",
            "name": name,
            "category": str(m.get("primary_category") or ""),
            "category_label": cat_cn,
            "type": str(m.get("model_type") or ""),
            "desc": "",
            "size": int(m.get("size_bytes") or 0),
            "installed": installed,
            "shared": (shared_exists and not local_exists) or bool(shared_exists and shared_name),
            "shared_name": shared_name,
            "supported": bool(m.get("supported", False)),
            "relpath": relpath,
            "config_relpath": str(m.get("config_relpath") or ""),
            "path": path,
            "local_path": local_path,
        })
    rows.sort(key=lambda x: (x["category_label"], x["name"].lower()))
    return rows


def lyric_migrate_legacy():
    """把旧版随引擎打包的 G2P 资源迁移到用户模型目录（仅在非符号链接的真实旧目录时执行）。"""
    if not os.path.isdir(LYRIC_LEGACY_G2P):
        return
    os.makedirs(LYRIC_G2P, exist_ok=True)
    pairs = [
        ("g2p_chinese_model", os.path.join(LYRIC_G2P, "g2p_chinese_model")),
        ("chinese_lexicon.txt", os.path.join(LYRIC_G2P, "chinese_lexicon.txt")),
    ]
    for name, dst in pairs:
        src = os.path.join(LYRIC_LEGACY_G2P, name)
        if os.path.islink(src) or not os.path.exists(src) or os.path.exists(dst):
            continue
        try:
            shutil.move(src, dst)
        except Exception:
            pass


def _lyric_file_ok(path, expected=0):
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
        if expected and os.path.getsize(path) != int(expected):
            return False
        return True
    except OSError:
        return False


def lyric_list(a=None):
    lyric_migrate_legacy()
    rows = []
    for entry in LYRIC_CATALOG:
        files = entry["files"]
        ok_count = 0
        total_actual = 0
        total_expected = 0
        missing = []
        for f in files:
            p = os.path.join(LYRIC_ROOT, entry["dir"], f["rel"])
            total_expected += int(f.get("size") or 0)
            if _lyric_file_ok(p, f.get("size") or 0):
                ok_count += 1
                total_actual += fsize(p)
            else:
                if os.path.isfile(p):
                    total_actual += fsize(p)
                missing.append(f["rel"])
        installed = ok_count == len(files)
        rows.append({
            "id": entry["id"],
            "name": entry["name"],
            "category": entry["category"],
            "category_label": entry["category_label"],
            "desc": entry["desc"],
            "required": bool(entry.get("required")),
            "installed": installed,
            "partial": (0 < ok_count < len(files)),
            "files_ok": ok_count,
            "files_total": len(files),
            "missing": missing,
            "size": total_actual,
            "expected_size": total_expected,
            "path": os.path.join(LYRIC_ROOT, entry["dir"]),
        })
    return rows


def lyric_download(a):
    item_id = str(a.get("id") or "").strip()
    entry = LYRIC_BY_ID.get(item_id)
    if not entry:
        raise RuntimeError("未知的改词模型组件：" + item_id)
    lyric_migrate_legacy()
    files = entry["files"]
    total_expected = sum(int(f.get("size") or 0) for f in files)
    done_bytes = sum(
        fsize(os.path.join(LYRIC_ROOT, entry["dir"], f["rel"]))
        for f in files
        if _lyric_file_ok(os.path.join(LYRIC_ROOT, entry["dir"], f["rel"]), f.get("size") or 0)
    )
    for f in files:
        dest = os.path.join(LYRIC_ROOT, entry["dir"], f["rel"])
        if _lyric_file_ok(dest, f.get("size") or 0):
            continue
        emit_progress(1 if total_expected <= 0 else max(1.0, min(99.0, done_bytes * 96.0 / total_expected)),
                      f"正在下载 {entry['name']} · {f['rel']}")
        base = done_bytes

        def on_prog(frac, _base=base, _rel=f["rel"]):
            if total_expected > 0:
                pct = max(1.0, min(99.0, 1.0 + (_base + frac * int(f.get("size") or 0)) * 96.0 / total_expected))
            else:
                pct = 50.0
            emit_progress(pct, f"正在下载 {entry['name']} · {_rel} · {int(frac * 100)}%")

        _download_file(f["urls"], dest, timeout=180, expected_size=int(f.get("size") or 0), on_progress=on_prog)
        if int(f.get("size") or 0) > 0 and fsize(dest) != int(f["size"]):
            actual = fsize(dest)
            try:
                os.remove(dest)
            except OSError:
                pass
            raise RuntimeError(f"文件大小校验失败：{f['rel']}（预期 {f['size']}，实际 {actual}）")
        done_bytes += fsize(dest)
    emit_progress(100, f"下载完成：{entry['name']}")
    return {"ok": True, "id": item_id, "message": f"已安装改词模型组件：{entry['name']}"}


def _trash_path(path):
    if not os.path.exists(path):
        return
    trash = os.path.expanduser("~/.Trash")
    os.makedirs(trash, exist_ok=True)
    target = unique_path(trash, os.path.basename(path))
    shutil.move(path, target)


def lyric_delete(a):
    item_id = str(a.get("id") or "").strip()
    entry = LYRIC_BY_ID.get(item_id)
    if not entry:
        raise RuntimeError("未知的改词模型组件：" + item_id)
    target = os.path.join(LYRIC_ROOT, entry["dir"])
    if not os.path.exists(target):
        return {"ok": True, "id": item_id, "message": f"未安装：{entry['name']}"}
    _trash_path(target)
    return {"ok": True, "id": item_id, "message": f"已删除并移到废纸篓：{entry['name']}"}


def lyric_export(a):
    item_id = str(a.get("model") or a.get("id") or "").strip()
    entry = LYRIC_BY_ID.get(item_id)
    if not entry:
        raise RuntimeError("未知的改词模型组件：" + item_id)
    dest_dir = a.get("dest") or os.path.join(WORKSPACE, "output", "conversion", "release_packs")
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, f"LyricEdit_{item_id}.zip")
    count = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in entry["files"]:
            p = os.path.join(LYRIC_ROOT, entry["dir"], f["rel"])
            if not os.path.isfile(p):
                continue
            arc = os.path.join(entry["dir"], f["rel"]).replace(os.sep, "/")
            zf.write(p, arc)
            count += 1
    if count == 0:
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise RuntimeError("该组件尚未安装，无法导出")
    return {"ok": True, "id": item_id, "path": out_path, "message": f"已导出：{os.path.basename(out_path)}"}


def lyric_import(a):
    src = str(a.get("path") or "").strip()
    if not src or not os.path.isfile(src):
        raise RuntimeError("请选择要导入的改词模型压缩包（.zip）")
    overwrite = bool(a.get("overwrite", False))
    os.makedirs(LYRIC_ROOT, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(src) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if not name or name.endswith("/"):
                continue
            norm = os.path.normpath(name)
            if os.path.isabs(norm) or norm.startswith(".."):
                continue
            parts = norm.split(os.sep)
            if parts[0] not in ("model", "g2p"):
                continue
            dst = os.path.join(LYRIC_ROOT, norm)
            if os.path.exists(dst) and not overwrite:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with zf.open(info) as rf, open(dst, "wb") as wf:
                shutil.copyfileobj(rf, wf)
            extracted += 1
    if extracted == 0:
        raise RuntimeError("压缩包里没有可导入的改词模型文件（需包含 model/ 或 g2p/ 目录）")
    return {"ok": True, "message": f"已导入 {extracted} 个文件到 {LYRIC_ROOT}"}


def _ssl_context():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        try:
            return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
        except Exception:
            return ssl._create_unverified_context()


def _http_get_json(urls, timeout=15):
    last = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SkyMS/1.0"})
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
    raise RuntimeError(f"读取仓库清单失败：{last}")


def _msst_repo_rows():
    raw = _http_get_json(MSST_REPO_URLS, timeout=6)
    zh = read_json(MSST_ZH)
    registered = set()
    for _, key, _ in CATS:
        registered.update((zh.get(key) or {}).keys())
    cat_labels = {
        "vocal_models": "人声分离",
        "single_stem_models": "单轨模型",
        "multi_stem_models": "多轨分离",
    }
    rows = []
    for key, v in (raw or {}).items():
        if not isinstance(v, dict):
            continue
        cls = str(v.get("model_class") or "")
        if cls == "VR_Models":
            continue
        name = str(v.get("model_name") or key or "").strip()
        if not name:
            continue
        w = os.path.join(MSST_PRETRAIN, name)
        stems = [str(v.get("primary_stem") or ""), str(v.get("secondary_stem") or "")]
        mtype = str(v.get("model_type") or "")
        if not mtype:
            low = name.lower()
            if "mel_band_roformer" in low or "melbandroformer" in low:
                mtype = "mel_band_roformer"
            elif "bs_roformer" in low:
                mtype = "bs_roformer"
            elif "mdx23c" in low:
                mtype = "mdx23c"
            elif "htdemucs" in low:
                mtype = "htdemucs"
            elif "bandit" in low:
                mtype = "bandit_v2"
            elif "apollo" in low:
                mtype = "apollo"
            elif "scnet" in low:
                mtype = "scnet"
        link = str(v.get("link") or "")
        mirror = link.replace("https://huggingface.co/", HF_MIRROR) if link.startswith("https://huggingface.co/") else link
        rows.append({
            "id": "repo:" + name,
            "engine": "msst_repo",
            "name": name,
            "model_class": cls,
            "category_label": cat_labels.get(cls, cls),
            "type": mtype,
            "stems": " / ".join([s for s in stems if s]),
            "size": int(v.get("model_size") or 0),
            "sha256": str(v.get("sha256") or ""),
            "link": link,
            "mirror": mirror,
            "installed": os.path.isfile(w) and fsize(w) > 0,
            "registered": name in registered,
        })
    rows.sort(key=lambda x: (x["model_class"], x["name"].lower()))
    return rows


MS_REPO_BASE = "https://www.modelscope.cn/models/pymss-project/pymss-models/resolve/master/"


def _modelscope_repo_rows():
    zh = read_json(MSST_ZH)
    registered = set()
    for _, key, _ in CATS:
        registered.update((zh.get(key) or {}).keys())
    idx = _msst_weight_index()
    rows = []
    for m in load_pymss_catalog():
        if not bool(m.get("supported", False)):
            continue
        name = str(m.get("name") or "").strip()
        if not name:
            continue
        rel = str(m.get("relpath") or "")
        cfg_rel = str(m.get("config_relpath") or "")
        if not rel:
            continue
        shared = _shared_msst_file(m, idx)
        cat_parts = [str(m.get("primary_category_cn") or "").strip(), str(m.get("secondary_category_cn") or "").strip()]
        cat_cn = " / ".join([x for x in cat_parts if x]) or str(m.get("primary_category") or "")
        rows.append({
            "id": "ms:" + name,
            "engine": "msst_repo",
            "name": name,
            "model_class": "modelscope",
            "category_label": cat_cn,
            "type": str(m.get("model_type") or ""),
            "stems": "",
            "size": int(m.get("size_bytes") or 0),
            "sha256": str(m.get("sha256") or ""),
            "link": MS_REPO_BASE + rel,
            "mirror": "",
            "config_url": (MS_REPO_BASE + cfg_rel) if cfg_rel else "",
            "source": "modelscope",
            "shared_name": shared,
            "installed": bool(shared) or os.path.isfile(os.path.join(MSST_PRETRAIN, name)),
            "registered": name in registered,
        })
    rows.sort(key=lambda x: (x["category_label"], x["name"].lower()))
    return rows


def msst_remote_list(a):
    cache = read_json(MSST_REPO_CACHE, {})
    warning = ""
    rows = None
    if isinstance(cache, dict) and isinstance(cache.get("models"), list) and cache.get("source") == "modelscope" and (time.time() - float(cache.get("fetched_at") or 0) < 21600):
        rows = cache["models"]
    if rows is None:
        source = "github"
        try:
            rows = _msst_repo_rows()
        except Exception as e:
            try:
                rows = _modelscope_repo_rows()
                source = "modelscope"
                warning = "GitHub 仓库不可达，已改用 ModelScope 模型库"
            except Exception as e2:
                warning = str(e)
                rows = []
        if rows:
            os.makedirs(MODELS_ROOT, exist_ok=True)
            write_json(MSST_REPO_CACHE, {"fetched_at": time.time(), "source": source, "models": rows})
    # refresh installed flags against disk
    for r in rows:
        if r.get("source") == "modelscope":
            r["installed"] = bool(r.get("shared_name")) or os.path.isfile(os.path.join(MSST_PRETRAIN, r.get("name", "")))
        else:
            r["installed"] = os.path.isfile(os.path.join(MSST_PRETRAIN, r.get("name", "")))
    return {"models": rows, "warning": warning}


def emit_progress(pct, label):
    try:
        print(f"@@PROGRESS@@{max(0.0, min(100.0, float(pct))):.1f}|{label}", flush=True)
    except Exception:
        pass


def _default_mirror_config():
    return {
        "_comment": "Sky MS 下载源配置。hf_mirrors 为 HuggingFace 镜像前缀；github_proxies 为 GitHub 加速代理（前缀后直接拼原 URL，或使用含 {url} 的模板）；file_mirrors 可为指定文件名/原 URL 添加优先尝试的自定义源。公共代理可能失效，请按需修改。",
        "hf_mirrors": ["https://hf-mirror.com/"],
        "github_proxies": [
            "https://ghproxy.net/",
            "https://ghfast.top/",
        ],
        "file_mirrors": {},
    }


def _normalize_prefix_list(value, suffix=None):
    if isinstance(value, str):
        value = [x.strip() for x in value.replace("\n", ",").split(",") if x.strip()]
    if not isinstance(value, list):
        return []
    out = []
    for x in value:
        if not isinstance(x, str):
            continue
        u = x.strip()
        if not u:
            continue
        if suffix and not u.endswith(suffix) and "{url}" not in u:
            u = u.rstrip("/") + suffix
        out.append(u)
    return out


def _load_mirror_config(create=True):
    cfg = {}
    if os.path.isfile(MIRROR_CONFIG_PATH):
        try:
            data = read_json(MIRROR_CONFIG_PATH, {})
            if isinstance(data, dict):
                cfg = data
        except Exception:
            cfg = {}
    defaults = _default_mirror_config()
    merged = dict(defaults)
    for k, v in cfg.items():
        if k in ("hf_mirrors", "github_proxies"):
            if isinstance(v, list):
                merged[k] = v
        elif k == "file_mirrors" and isinstance(v, dict):
            merged[k] = v
        elif k not in defaults:
            merged[k] = v
    if create and not os.path.isfile(MIRROR_CONFIG_PATH):
        try:
            write_json(MIRROR_CONFIG_PATH, merged)
        except Exception:
            pass
    return merged


def _expand_download_urls(urls, dest):
    cfg = _load_mirror_config()
    base_urls = [str(u).strip() for u in (urls or []) if str(u or "").strip()]
    out = []
    seen = set()

    def add(u):
        if not u or not isinstance(u, str):
            return
        u = u.strip()
        if not u or u in seen:
            return
        seen.add(u)
        out.append(u)

    # 1) 用户自定义源优先（按原 URL / URL 文件名 / 目标文件名匹配）
    file_mirrors = cfg.get("file_mirrors") or {}
    keys = []
    dest_base = os.path.basename(dest)
    if dest_base:
        keys.append(dest_base)
    for u in base_urls:
        keys.append(u)
        try:
            bn = os.path.basename(u.split("?", 1)[0].split("#", 1)[0])
            if bn:
                keys.append(bn)
        except Exception:
            pass
    emitted_keys = set()
    for k in keys:
        if k in emitted_keys:
            continue
        emitted_keys.add(k)
        val = file_mirrors.get(k)
        if isinstance(val, str):
            val = [val]
        if isinstance(val, list):
            for u in val:
                add(u)

    # 2) 清单里的原始候选（官方直链 + 清单内置固定镜像）
    for u in base_urls:
        add(u)

    # 3) 配置的 HF 镜像（排除清单里已包含的）
    hf_mirrors = _normalize_prefix_list(cfg.get("hf_mirrors") or [], suffix="/")
    for u in base_urls:
        if u.startswith("https://huggingface.co/"):
            tail = u[len("https://huggingface.co/"):]
            for m in hf_mirrors:
                add((m.replace("{url}", u) if "{url}" in m else m + tail))

    # 4) 配置的 GitHub 代理
    github_proxies = _normalize_prefix_list(cfg.get("github_proxies") or [], suffix=None)
    gh_prefixes = ("https://github.com/", "https://raw.githubusercontent.com/", "https://objects.githubusercontent.com/")
    for u in base_urls:
        if u.startswith(gh_prefixes):
            for p in github_proxies:
                add(p.replace("{url}", u) if "{url}" in p else p.rstrip("/") + "/" + u)
    return out


def mirror_config_get(a=None):
    cfg = _load_mirror_config(create=True)
    return {"ok": True, "path": MIRROR_CONFIG_PATH, "config": cfg}


def mirror_config_set(a):
    cfg = _load_mirror_config(create=True)
    if "hf_mirrors" in a:
        cfg["hf_mirrors"] = _normalize_prefix_list(a.get("hf_mirrors"), suffix="/")
    if "github_proxies" in a:
        cfg["github_proxies"] = _normalize_prefix_list(a.get("github_proxies"), suffix=None)
    if "file_mirrors" in a:
        fm = a.get("file_mirrors")
        if isinstance(fm, dict):
            clean = {}
            for k, v in fm.items():
                if not str(k).strip():
                    continue
                if isinstance(v, str):
                    vals = [v.strip()] if v.strip() else []
                elif isinstance(v, list):
                    vals = [str(x).strip() for x in v if str(x).strip()]
                else:
                    vals = []
                if vals:
                    clean[str(k).strip()] = vals
            cfg["file_mirrors"] = clean
    write_json(MIRROR_CONFIG_PATH, cfg)
    return {"ok": True, "message": "镜像配置已保存", "path": MIRROR_CONFIG_PATH, "config": cfg}


def _download_file(urls, dest, sha256="", timeout=60, expected_size=0, on_progress=None):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    candidates = _expand_download_urls(urls, dest)
    if not candidates:
        raise RuntimeError("下载失败：没有可用的下载地址")
    last = None
    last_url = ""
    for idx, url in enumerate(candidates):
        if not url:
            continue
        tmp = dest + ".part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SkyMS/1.0"})
            # 连接探测超时不要太长，避免主线路不可达时长时间卡住；拿到响应后恢复原超时
            probe_timeout = min(float(timeout or 60), 15.0)
            with urllib.request.urlopen(req, timeout=probe_timeout, context=_ssl_context()) as r:
                try:
                    sock = r.fp.raw._sock
                    if sock is not None:
                        sock.settimeout(float(timeout or 60))
                except Exception:
                    pass
                total = 0
                try:
                    total = int(r.headers.get("Content-Length") or 0)
                except Exception:
                    total = 0
                if total <= 0:
                    total = int(expected_size or 0)
                done = 0
                last_emit = 0.0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if on_progress and total > 0:
                            now = time.time()
                            frac = min(1.0, done / float(total))
                            if now - last_emit >= 0.3 or done >= total:
                                last_emit = now
                                on_progress(frac)
            if on_progress:
                on_progress(1.0)
            if sha256:
                h = hashlib.sha256()
                with open(tmp, "rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
                if h.hexdigest().lower() != str(sha256).lower():
                    raise RuntimeError("SHA256 校验失败")
            os.replace(tmp, dest)
            return url
        except Exception as e:
            last = e
            last_url = url
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            if idx + 1 < len(candidates):
                print(f"[下载] 源失败（{e}），切换备用源…", flush=True)
    raise RuntimeError(f"下载失败（已尝试 {len(candidates)} 个源，最后源 {last_url}）：{last}")

def msst_download(a):
    name = str(a.get("name") or "").strip()
    if not name:
        raise RuntimeError("未指定模型")
    rows = msst_remote_list({}).get("models") or []
    entry = next((r for r in rows if r.get("name") == name), None)
    if not entry:
        raise RuntimeError(f"仓库中找不到模型：{name}")
    os.makedirs(MSST_PRETRAIN, exist_ok=True)
    os.makedirs(MSST_CONFIGS, exist_ok=True)
    dst = os.path.join(MSST_PRETRAIN, name)
    downloaded_weight = False
    shared_name = entry.get("shared_name") or ""
    if not os.path.isfile(dst) and not os.path.exists(dst):
        if shared_name and os.path.isfile(os.path.join(MSST_PRETRAIN, shared_name)):
            os.symlink(os.path.join(MSST_PRETRAIN, shared_name), dst)
        else:
            urls = []
            mirror = entry.get("mirror") or ""
            link = entry.get("link") or ""
            if mirror:
                urls.append(mirror)
            if link and link not in urls:
                urls.append(link)
            emit_progress(1, f"开始下载 {name}")
            _download_file(urls, dst, entry.get("sha256") or "", expected_size=int(entry.get("size") or 0),
                           on_progress=(lambda f: emit_progress(1 + f * 90, f"正在下载 {name} · {int(f * 100)}%")))
            downloaded_weight = True
    # config yaml
    emit_progress(92, f"正在下载配置 {name}")
    cls = entry.get("model_class") or ""
    cfg_urls = []
    if entry.get("config_url"):
        cfg_urls.append(entry.get("config_url") + "?download=true")
        cfg_urls.append(entry.get("config_url"))
    for base in MSST_CONFIG_URL_BASES:
        cfg_urls.extend([
            f"{base}{cls}/{name}.yaml",
            f"{base}{cls}/{os.path.splitext(name)[0]}.yaml",
        ])
    cfg_dst = os.path.join(MSST_CONFIGS, name + ".yaml")
    config_ok = os.path.isfile(cfg_dst)
    if not config_ok:
        try:
            _download_file(cfg_urls, cfg_dst)
            config_ok = True
        except Exception:
            config_ok = False
    zh = read_json(MSST_ZH)
    en = read_json(MSST_EN)
    if config_ok and name not in (zh.get("config_paths") or {}):
        low = name.lower()
        if "dereverb" in low or "deverb" in low or "reverb" in low:
            cat = "reverb"
        elif "karaoke" in low:
            cat = "kara"
        elif entry.get("model_class") == "vocal_models" or "vocal" in low:
            cat = "vocal"
        else:
            cat = "other"
        mtype = entry.get("type") or "mel_band_roformer"
        main_track = (entry.get("stems") or "vocals").split("/")[0].strip() or "vocals"
        for obj in (zh, en):
            for _, key, _ in CATS:
                (obj.setdefault(key, {})).pop(name, None)
            obj.setdefault(CAT_KEYS[cat], {})[name] = ""
            obj.setdefault("config_paths", {})[name] = ["configs/" + os.path.basename(cfg_dst)]
            obj.setdefault("model_types", {})[name] = mtype
            obj.setdefault("main_tracks", {})[name] = main_track
        write_json(MSST_ZH, zh)
        write_json(MSST_EN, en)
    msg = f"已下载 MSST 模型：{name}"
    if not downloaded_weight:
        msg = f"已有权重，跳过下载：{name}"
    if not config_ok:
        msg += "（配置 YAML 下载失败）"
    emit_progress(100, f"下载完成：{name}")
    return {"ok": True, "message": msg, "name": name}


def _find_pymss_entry(name):
    wanted = _norm_stem(name)
    for m in load_pymss_catalog():
        names = [m.get("name", "")] + list(m.get("aliases") or [])
        if str(name) in names or any(_norm_stem(x) == wanted for x in names):
            return m
    return None


def pymss_download(a):
    name = str(a.get("name") or a.get("model") or "").strip()
    entry = _find_pymss_entry(name)
    if not entry:
        raise RuntimeError(f"PyMSS 目录中找不到模型：{name}")
    real_name = entry.get("name", name)
    relpath = str(entry.get("relpath") or real_name)
    local_path = os.path.join(PYMSS_MODELS, relpath)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    idx = _msst_weight_index()
    shared_name = _shared_msst_file(entry, idx)
    if shared_name:
        if not os.path.exists(local_path):
            os.symlink(os.path.join(MSST_PRETRAIN, shared_name), local_path)
        # shared config from MSST configs if available
        zh = read_json(MSST_ZH)
        cfgs = zh.get("config_paths", {}).get(shared_name) or []
        cfg_rel = str(entry.get("config_relpath") or "")
        if cfg_rel and cfgs:
            cfg_src = os.path.join(MSST, cfgs[0])
            cfg_dst = os.path.join(PYMSS_MODELS, cfg_rel)
            if os.path.isfile(cfg_src):
                os.makedirs(os.path.dirname(cfg_dst), exist_ok=True)
                if not os.path.exists(cfg_dst):
                    os.symlink(cfg_src, cfg_dst)
        emit_progress(100, f"已复用共用权重：{real_name}")
        return {"ok": True, "message": f"已复用共用权重：{real_name}（指向 {shared_name}）"}
    if os.path.exists(local_path):
        emit_progress(100, f"模型已安装：{real_name}")
        return {"ok": True, "message": f"模型已安装：{real_name}"}
    # download via pymss catalog downloader (ModelScope)
    from pymss.model_download import download_model
    emit_progress(1, f"开始下载 {real_name}")
    last_pct = [0.0]
    def _py_progress(done, total, message=""):
        try:
            pct = min(99.0, float(done) * 100.0 / float(total)) if total else last_pct[0]
        except Exception:
            pct = last_pct[0]
        last_pct[0] = max(last_pct[0], pct)
        emit_progress(max(1.0, last_pct[0]), f"正在下载 {real_name} · {int(max(1.0, last_pct[0]))}%")
    res = download_model(real_name, model_dir=PYMSS_MODELS, source="modelscope", verify=True, force=False, progress_callback=_py_progress)
    emit_progress(100, f"下载完成：{real_name}")
    return {"ok": True, "message": f"已下载 PyMSS 模型：{real_name}", "result": str(res)[:200]}


def pymss_delete(a):
    name = str(a.get("name") or a.get("model") or "").strip()
    entry = _find_pymss_entry(name)
    if not entry:
        raise RuntimeError(f"PyMSS 目录中找不到模型：{name}")
    real_name = entry.get("name", name)
    relpath = str(entry.get("relpath") or real_name)
    local_path = os.path.join(PYMSS_MODELS, relpath)
    removed = False
    for rel in [relpath, str(entry.get("config_relpath") or "")] + list(entry.get("auxiliary_relpaths") or []):
        if not rel:
            continue
        p = os.path.join(PYMSS_MODELS, rel)
        if os.path.islink(p):
            os.unlink(p)
            removed = True
        elif os.path.isfile(p):
            trash_file(p)
            removed = True
    if not removed:
        raise RuntimeError(f"模型未安装：{real_name}")
    return {"ok": True, "message": f"已删除 PyMSS 条目：{real_name}（共用 MSST 权重不会删除）"}


MS_SVC_HUB_MANIFEST = "xb-svcb-model.json"
MS_SVC_HUB_MAGIC = "XB-SVCB-VOICE-MODEL"


def _ms_api_json(url, method="GET", body=None, timeout=20):
    data = None
    headers = {"User-Agent": "SkyMS/1.0"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r:
        return json.loads(r.read().decode("utf-8"))


def _svc_hub_manifest(repo_id):
    import urllib.parse
    repo = urllib.parse.quote(repo_id.strip("/"), safe="/")
    q = urllib.parse.urlencode({"FilePath": MS_SVC_HUB_MANIFEST, "Revision": "master"})
    url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo?{q}"
    try:
        data = _ms_api_json(url, timeout=10)
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("magic") != MS_SVC_HUB_MAGIC:
        return None
    if not isinstance(data.get("files"), dict) or not data["files"].get("main_model"):
        return None
    return data


def svc_hub_list(a):
    from concurrent.futures import ThreadPoolExecutor
    q = str(a.get("q") or "").strip()
    name_query = q if q else "xb-svcb"
    warning = ""
    try:
        d = _ms_api_json("https://www.modelscope.cn/api/v1/models", method="PUT",
                         body={"Name": name_query, "PageNumber": 1, "PageSize": 60}, timeout=20)
    except Exception as e:
        return {"models": [], "warning": f"ModelScope 搜索失败：{e}"}
    raw = ((d.get("Data") or {}).get("Models") or [])[:60]
    cands = []
    for m in raw:
        owner = str(m.get("CreatedBy") or m.get("Path") or "").strip("/")
        name = str(m.get("Name") or "").strip()
        if not owner or not name:
            continue
        if not q and "xb-svcb" not in name.lower():
            continue
        cands.append((f"{owner}/{name}", m))
    rows = []
    def _one(pair):
        repo_id, m = pair
        man = _svc_hub_manifest(repo_id)
        if not man:
            return None
        files = man.get("files") or {}
        fw = str(man.get("framework") or "")
        display = str(man.get("name") or m.get("ChineseName") or repo_id.split("/")[-1])
        main = str(files.get("main_model") or "")
        cfg = str(files.get("main_config") or "")
        stem = os.path.splitext(os.path.basename(main))[0]
        installed = bool(stem) and os.path.isfile(os.path.join(SVC_MODELS, stem + ".pth"))
        desc = str(man.get("description") or m.get("Description") or "")
        tags = man.get("tags") if isinstance(man.get("tags"), list) else []
        row = {
            "id": "svchub:" + repo_id,
            "engine": "svc_hub",
            "repo_id": repo_id,
            "name": display,
            "framework": fw,
            "framework_label": str(man.get("framework_label") or fw),
            "sample_rate": str(man.get("sample_rate") or ""),
            "desc": desc,
            "tags": [str(t) for t in tags],
            "files": files,
            "main_model": os.path.basename(main),
            "compatible": (fw == "so-vits-svc" and bool(cfg)),
            "installed": installed,
            "downloads": int(m.get("Downloads") or 0),
        }
        return row
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_one, cands):
            if r:
                rows.append(r)
    rows.sort(key=lambda x: (not x.get("compatible"), not x.get("installed"), -x.get("downloads", 0), x["name"].lower()))
    return {"models": rows, "warning": warning}


def _download_ms_repo_file(repo_id, file_path, dest, on_chunk=None, expected_size=0):
    import urllib.parse
    repo = urllib.parse.quote(repo_id.strip("/"), safe="/")
    q = urllib.parse.urlencode({"FilePath": file_path, "Revision": "master"})
    url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo?{q}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "SkyMS/1.0"})
    with urllib.request.urlopen(req, timeout=120, context=_ssl_context()) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 512)
            if not chunk:
                break
            f.write(chunk)
            if on_chunk:
                on_chunk(len(chunk))
    actual = os.path.getsize(tmp)
    if expected_size and actual != expected_size:
        try: os.remove(tmp)
        except OSError: pass
        raise RuntimeError(f"大小校验失败：{os.path.basename(file_path)} {actual}/{expected_size}")
    os.replace(tmp, dest)


def svc_hub_download(a):
    import urllib.parse
    repo_id = str(a.get("repo_id") or "").strip().strip("/")
    if "/" not in repo_id:
        raise RuntimeError("无效的 ModelScope 仓库")
    man = _svc_hub_manifest(repo_id)
    if not man:
        raise RuntimeError("模型清单校验失败，不是 XB-SVCB 音色模型")
    fw = str(man.get("framework") or "")
    if fw != "so-vits-svc":
        raise RuntimeError(f"当前只支持下载 So-VITS-SVC 架构模型（该模型为 {man.get('framework_label') or fw}）")
    files = man.get("files") or {}
    main_name = os.path.basename(str(files.get("main_model") or ""))
    cfg_name = str(files.get("main_config") or "")
    if not main_name or not cfg_name:
        raise RuntimeError("模型清单缺少主权重或主配置")
    stem = os.path.splitext(main_name)[0]
    main_dst = os.path.join(SVC_MODELS, main_name if main_name.lower().endswith(".pth") else stem + ".pth")
    main_base = os.path.basename(main_dst)
    cfg_dst = os.path.join(SVC_MODELS, os.path.splitext(main_base)[0] + ".json")
    jobs = [(str(files.get("main_model")), main_dst)]
    jobs.append((cfg_name, cfg_dst))
    if files.get("diffusion_model"):
        jobs.append((str(files.get("diffusion_model")), os.path.join(SVC_DIFF, os.path.basename(str(files.get("diffusion_model"))))))
    if files.get("diffusion_config"):
        jobs.append((str(files.get("diffusion_config")), os.path.join(SVC_MODELS, os.path.basename(str(files.get("diffusion_config"))))))
    # sizes
    sizes = {}
    try:
        repo = urllib.parse.quote(repo_id, safe="/")
        fd = _ms_api_json(f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true", timeout=20)
        for rec in ((fd.get("Data") or {}).get("Files") or []):
            p = str(rec.get("Path") or "")
            if p:
                sizes[p] = int(rec.get("Size") or 0)
    except Exception:
        pass
    total = sum(max(0, sizes.get(path, 0)) for path, _ in jobs) or 0
    done = [0]
    emit_progress(1, f"开始下载 {man.get('name') or repo_id}")
    for src, dst in jobs:
        exp = max(0, sizes.get(src, 0))
        def _cb(n):
            done[0] += n
            if total > 0:
                emit_progress(1 + min(99.0, done[0] * 98.0 / total), f"正在下载 {os.path.basename(dst)} · {int(min(100, done[0]*100/total))}%")
            else:
                emit_progress(50, f"正在下载 {os.path.basename(dst)}")
        _download_ms_repo_file(repo_id, src, dst, on_chunk=_cb, expected_size=exp)
    emit_progress(100, f"下载完成：{man.get('name') or repo_id}")
    return {"ok": True, "message": f"已下载 So-VITS-SVC 模型：{man.get('name') or repo_id}", "model": main_base}


# ---------------------------------------------------------------------------
# SVC 底模 / 运行组件（只包含推理运行依赖；不含训练底模 G_0/D_0/model_0.pt 与用户音色模型）
# 清单与官方下载地址对应 so-vits-svc 4.1 README_zh_CN.md；HF 源带 hf-mirror.com 回退。
# ---------------------------------------------------------------------------
SVC_PRETRAIN_CATALOG = [
    {
        "id": "contentvec", "required": True, "name": "ContentVec 编码器", "category": "encoder", "category_label": "编码器",
        "desc": "默认编码器 vec768l12 / vec256l9 必需（hubert_base.pt，安装为 checkpoint_best_legacy_500.pt）",
        "filename": "checkpoint_best_legacy_500.pt", "kind": "file", "size": 189507909,
        "urls": [
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
            "https://hf-mirror.com/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
        ],
    },
    {
        "id": "hubertsoft", "required": False, "name": "HubertSoft 编码器", "category": "encoder", "category_label": "编码器",
        "desc": "仅当模型编码器为 hubertsoft 时需要（vec768l12 模型不用）",
        "filename": "hubert-soft-0d54a1f4.pt", "kind": "file", "size": 378435957,
        "urls": ["https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt"],
    },
    {
        "id": "whisper_ppg", "required": False, "name": "Whisper-ppg 编码器（medium）", "category": "encoder", "category_label": "编码器",
        "desc": "仅当模型编码器为 whisper-ppg 时需要（推理切片需 ≤30s）",
        "filename": "medium.pt", "kind": "file", "size": 1528008539,
        "urls": ["https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt"],
    },
    {
        "id": "whisper_ppg_large", "required": False, "name": "Whisper-ppg-large 编码器（large-v2）", "category": "encoder", "category_label": "编码器",
        "desc": "whisper-ppg-large 使用的 Whisper large-v2 权重",
        "filename": "large-v2.pt", "kind": "file", "size": 3086999982,
        "urls": ["https://openaipublic.azureedge.net/main/whisper/models/81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt"],
    },
    {
        "id": "cnhubertlarge", "required": False, "name": "cnhubertlarge 编码器", "category": "encoder", "category_label": "编码器",
        "desc": "cnhubertlarge 使用的中文 HuBERT large fairseq 权重",
        "filename": "chinese-hubert-large-fairseq-ckpt.pt", "kind": "file", "size": 3799503913,
        "urls": [
            "https://huggingface.co/TencentGameMate/chinese-hubert-large/resolve/main/chinese-hubert-large-fairseq-ckpt.pt",
            "https://hf-mirror.com/TencentGameMate/chinese-hubert-large/resolve/main/chinese-hubert-large-fairseq-ckpt.pt",
        ],
    },
    {
        "id": "dphubert", "required": False, "name": "DPHuBERT 编码器", "category": "encoder", "category_label": "编码器",
        "desc": "dphubert 使用的 DPHuBERT-sp0.75 蒸馏 HuBERT 权重",
        "filename": "DPHuBERT-sp0.75.pth", "kind": "file", "size": 99132650,
        "urls": [
            "https://huggingface.co/pyf98/DPHuBERT/resolve/main/DPHuBERT-sp0.75.pth",
            "https://hf-mirror.com/pyf98/DPHuBERT/resolve/main/DPHuBERT-sp0.75.pth",
        ],
    },
    {
        "id": "rmvpe", "required": True, "name": "RMVPE F0 预测器", "category": "f0", "category_label": "F0 预测器",
        "desc": "默认 F0 预测器 rmvpe 必需（推荐）",
        "filename": "rmvpe.pt", "kind": "file", "size": 368492925,
        "urls": [
            "https://huggingface.co/datasets/ylzz1997/rmvpe_pretrain_model/resolve/main/rmvpe.pt",
            "https://hf-mirror.com/datasets/ylzz1997/rmvpe_pretrain_model/resolve/main/rmvpe.pt",
        ],
    },
    {
        "id": "fcpe", "required": False, "name": "FCPE F0 预测器", "category": "f0", "category_label": "F0 预测器",
        "desc": "仅当 F0 预测器选择 fcpe 时需要（备选，69MB）",
        "filename": "fcpe.pt", "kind": "file", "size": 69005189,
        "urls": [
            "https://huggingface.co/datasets/ylzz1997/rmvpe_pretrain_model/resolve/main/fcpe.pt",
            "https://hf-mirror.com/datasets/ylzz1997/rmvpe_pretrain_model/resolve/main/fcpe.pt",
        ],
    },
    {
        "id": "nsf_hifigan", "required": False, "name": "NSF-HIFIGAN 声码器", "category": "vocoder", "category_label": "声码器",
        "desc": "仅开启「NSF_HIFIGAN 增强」时需要（默认关闭；zip 自动解压到 pretrain/nsf_hifigan）",
        "filename": "nsf_hifigan", "kind": "zip_dir", "size": 52778967,
        "urls": ["https://github.com/openvpi/vocoders/releases/download/nsf-hifigan-v1/nsf_hifigan_20221211.zip"],
    },
]


def _svc_pretrain_installed(item):
    if item.get("kind") == "zip_dir":
        d = os.path.join(SVC_PRETRAIN, item["filename"])
        return os.path.isfile(os.path.join(d, "model")) and os.path.isfile(os.path.join(d, "config.json"))
    return os.path.isfile(os.path.join(SVC_PRETRAIN, item["filename"]))


def svc_pretrain_list(a=None):
    rows = []
    # 必装项置顶（保持清单内顺序），其余随后
    ordered = sorted(SVC_PRETRAIN_CATALOG, key=lambda it: (0 if it.get("required") else 1))
    for it in ordered:
        installed = _svc_pretrain_installed(it)
        if it.get("kind") == "zip_dir":
            path = os.path.join(SVC_PRETRAIN, it["filename"])
            actual = fsize(os.path.join(path, "model")) if installed else 0
        else:
            path = os.path.join(SVC_PRETRAIN, it["filename"])
            actual = fsize(path) if installed else 0
        rows.append({
            "id": it["id"], "name": it["name"], "category": it["category"],
            "category_label": it["category_label"], "desc": it["desc"],
            "filename": it["filename"], "size": actual or int(it.get("size") or 0),
            "installed": installed, "required": bool(it.get("required")), "path": path,
        })
    return {"items": rows, "pretrain_dir": SVC_PRETRAIN}


def svc_pretrain_download(a):
    item_id = str(a.get("id") or "").strip()
    item = next((it for it in SVC_PRETRAIN_CATALOG if it["id"] == item_id), None)
    if not item:
        raise RuntimeError("未知的 So-VITS-SVC 底模：" + item_id)
    os.makedirs(SVC_PRETRAIN, exist_ok=True)
    if _svc_pretrain_installed(item):
        return {"ok": True, "message": f"已安装 {item['name']}，无需重复下载", "id": item_id}
    name = item["name"]
    urls = item.get("urls") or []
    expected = int(item.get("size") or 0)
    if item.get("kind") == "zip_dir":
        import zipfile
        zip_path = os.path.join(SVC_PRETRAIN, ".download_" + item_id + ".zip")
        emit_progress(1, f"开始下载 {name}")
        _download_file(urls, zip_path, timeout=120, expected_size=expected,
                       on_progress=lambda f: emit_progress(1 + f * 88.0, f"正在下载 {name} · {int(f * 100)}%"))
        if expected and fsize(zip_path) != expected:
            try: os.remove(zip_path)
            except OSError: pass
            raise RuntimeError(f"大小校验失败：{name}")
        target = os.path.join(SVC_PRETRAIN, item["filename"])
        if os.path.isdir(target):
            shutil.rmtree(target, ignore_errors=True)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(SVC_PRETRAIN)
        finally:
            try: os.remove(zip_path)
            except OSError: pass
        if not (os.path.isfile(os.path.join(target, "model")) and os.path.isfile(os.path.join(target, "config.json"))):
            raise RuntimeError("解压后缺少 model/config.json，请检查压缩包")
        emit_progress(100, f"下载完成：{name}")
        return {"ok": True, "message": f"已安装 So-VITS-SVC 底模：{name}", "id": item_id}
    dest = os.path.join(SVC_PRETRAIN, item["filename"])
    emit_progress(1, f"开始下载 {name}")
    _download_file(urls, dest, timeout=120, expected_size=expected,
                   on_progress=lambda f: emit_progress(1 + f * 98.0, f"正在下载 {name} · {int(f * 100)}%"))
    if expected and fsize(dest) != expected:
        try: os.remove(dest)
        except OSError: pass
        raise RuntimeError(f"大小校验失败：{name}")
    emit_progress(100, f"下载完成：{name}")
    return {"ok": True, "message": f"已安装 So-VITS-SVC 底模：{name}", "id": item_id}


# ---------------------------------------------------------------------------
# SVC 训练底模（So-VITS 4.1 G_0/D_0 与扩散 model_0；来源 HuggingFace Sucial/so-vits-svc4.1-pretrain_model）
# 本地路径与 svc_bridge.py 的 PRETRAIN / DIFF_PRETRAIN 保持一致。
# ---------------------------------------------------------------------------
_SVC_TRAIN_BASE = "https://huggingface.co/Sucial/so-vits-svc4.1-pretrain_model/resolve/main/"
_SVC_TRAIN_MIRROR = "https://hf-mirror.com/Sucial/so-vits-svc4.1-pretrain_model/resolve/main/"
# 固定国内镜像：ModelScope LeeAPeng/So-VITS-SVC4.1（路径多一层 so-vits-svc/pre_trained_model/，全部文件大小已核对一致）
_SVC_TRAIN_MS = "https://www.modelscope.cn/models/LeeAPeng/So-VITS-SVC4.1/resolve/master/so-vits-svc/pre_trained_model/"
SVC_TRAIN_PRETRAIN_CATALOG = [
    {
        "id": "train_vec768l12", "required": True, "name": "So-VITS-SVC 训练底模（vec768l12）", "category": "sovits", "category_label": "So-VITS-SVC 训练",
        "desc": "默认 ContentVec vec768l12 的生成器 / 判别器底模（G_0.pth + D_0.pth）；默认训练必装，其余底模按编码器选用",
        "local_dir": "768l12",
        "files": [
            {"filename": "G_0.pth", "remote": "vec768l12/G_0.pth", "ms_remote": "768l12/G_0.pth", "size": 209268661},
            {"filename": "D_0.pth", "remote": "vec768l12/D_0.pth", "ms_remote": "768l12/D_0.pth", "size": 187027770},
        ],
    },
    {
        "id": "train_vec768l12_tiny", "name": "So-VITS-SVC 训练底模（vec768l12 tiny）", "category": "sovits", "category_label": "So-VITS-SVC 训练",
        "desc": "tiny 模式 vec768l12_vol_emb 的生成器 / 判别器底模（G_0.pth + D_0.pth）",
        "local_dir": "tiny/vec768l12_vol_emb",
        "files": [
            {"filename": "G_0.pth", "remote": "tiny/vec768l12_vol_emb/G_0.pth", "ms_remote": "tiny/vec768l12_vol_emb/G_0.pth", "size": 128459314},
            {"filename": "D_0.pth", "remote": "tiny/vec768l12_vol_emb/D_0.pth", "ms_remote": "tiny/vec768l12_vol_emb/D_0.pth", "size": 187029190},
        ],
    },
    {
        "id": "train_hubertsoft", "name": "So-VITS-SVC 训练底模（hubertsoft）", "category": "sovits", "category_label": "So-VITS-SVC 训练",
        "desc": "HubertSoft 编码器的生成器 / 判别器底模（G_0.pth + D_0.pth）",
        "local_dir": "hubertsoft",
        "files": [
            {"filename": "G_0.pth", "remote": "hubertsoft/G_0.pth", "ms_remote": "hubertsoft/G_0.pth", "size": 152358837},
            {"filename": "D_0.pth", "remote": "hubertsoft/D_0.pth", "ms_remote": "hubertsoft/D_0.pth", "size": 187027770},
        ],
    },
    {
        "id": "train_whisper_ppg", "name": "So-VITS-SVC 训练底模（whisper-ppg）", "category": "sovits", "category_label": "So-VITS-SVC 训练",
        "desc": "Whisper-ppg 编码器的生成器 / 判别器底模（G_0.pth + D_0.pth）",
        "local_dir": "whisper-ppg",
        "files": [
            {"filename": "G_0.pth", "remote": "whisper-ppg/G_0.pth", "ms_remote": "whisper-ppg/G_0.pth", "size": 237719813},
            {"filename": "D_0.pth", "remote": "whisper-ppg/D_0.pth", "ms_remote": "whisper-ppg/D_0.pth", "size": 187027205},
        ],
    },
    {
        "id": "train_vec256l9", "name": "So-VITS-SVC 训练底模（vec256l9）", "category": "sovits", "category_label": "So-VITS-SVC 训练",
        "desc": "vec256l9 编码器的生成器 / 判别器底模（G_0.pth + D_0.pth）",
        "local_dir": "",
        "files": [
            {"filename": "G_0.pth", "remote": "vec256l9/G_0.pth", "ms_remote": "G_0.pth", "size": 180619621},
            {"filename": "D_0.pth", "remote": "vec256l9/D_0.pth", "ms_remote": "D_0.pth", "size": 187018271},
        ],
    },
    {
        "id": "diff_vec768l12", "name": "扩散训练底模（vec768l12）", "category": "diff", "category_label": "扩散训练",
        "desc": "vec768l12 扩散模型预训练底模 model_0.pt",
        "local_dir": "diffusion/768l12",
        "files": [
            {"filename": "model_0.pt", "remote": "diffusion/768l12/model_0.pt", "ms_remote": "diffusion/768l12/model_0.pt", "size": 220895384},
        ],
    },
    {
        "id": "diff_768l12_max100", "name": "扩散训练底模（vec768l12 max100）", "category": "diff", "category_label": "扩散训练",
        "desc": "浅扩散 k_step_max=100 使用的 model_0.pt",
        "local_dir": "diffusion/768l12/max100",
        "files": [
            {"filename": "model_0.pt", "remote": "diffusion/768l12/max100/model_0.pt", "ms_remote": "diffusion/768l12/max100/model_0.pt", "size": 325929182},
        ],
    },
    {
        "id": "diff_hubertsoft", "name": "扩散训练底模（hubertsoft）", "category": "diff", "category_label": "扩散训练",
        "desc": "hubertsoft 扩散模型预训练底模 model_0.pt",
        "local_dir": "diffusion/hubertsoft",
        "files": [
            {"filename": "model_0.pt", "remote": "diffusion/hubertsoft/model_0.pt", "ms_remote": "diffusion/hubertsoft/model_0.pt", "size": 220371096},
        ],
    },
    {
        "id": "diff_whisper_ppg", "name": "扩散训练底模（whisper-ppg）", "category": "diff", "category_label": "扩散训练",
        "desc": "whisper-ppg 扩散模型预训练底模 model_0.pt",
        "local_dir": "diffusion/whisper-ppg",
        "files": [
            {"filename": "model_0.pt", "remote": "diffusion/whisper-ppg/model_0.pt", "ms_remote": "diffusion/whisper-ppg/model_0.pt", "size": 221156297},
        ],
    },
]


def _svc_train_file_ok(it, f):
    path = os.path.join(SVC_TRAIN_PRETRAIN, it["local_dir"], f["filename"])
    expected = int(f.get("size") or 0)
    return os.path.isfile(path) and (not expected or fsize(path) == expected)


def _svc_train_installed(it):
    return all(_svc_train_file_ok(it, f) for f in it["files"])


def svc_train_pretrain_list(a=None):
    rows = []
    ordered = sorted(SVC_TRAIN_PRETRAIN_CATALOG, key=lambda it: (0 if it.get("required") else 1))
    for it in ordered:
        installed = _svc_train_installed(it)
        actual = 0
        for f in it["files"]:
            fp = os.path.join(SVC_TRAIN_PRETRAIN, it["local_dir"], f["filename"])
            if os.path.isfile(fp):
                actual += fsize(fp)
        path = os.path.join(SVC_TRAIN_PRETRAIN, it["local_dir"]) if it["local_dir"] else os.path.join(SVC_TRAIN_PRETRAIN, it["files"][0]["filename"])
        rows.append({
            "id": it["id"], "name": it["name"], "category": it["category"],
            "category_label": it["category_label"], "desc": it["desc"],
            "filename": " + ".join(f["filename"] for f in it["files"]),
            "size": actual or sum(int(f.get("size") or 0) for f in it["files"]),
            "installed": installed, "required": bool(it.get("required")), "path": path,
        })
    return {"items": rows, "pretrain_dir": SVC_TRAIN_PRETRAIN}


def svc_train_pretrain_download(a):
    item_id = str(a.get("id") or "").strip()
    item = next((it for it in SVC_TRAIN_PRETRAIN_CATALOG if it["id"] == item_id), None)
    if not item:
        raise RuntimeError("未知的 So-VITS-SVC 训练底模：" + item_id)
    if _svc_train_installed(item):
        return {"ok": True, "message": f"已安装 {item['name']}，无需重复下载", "id": item_id}
    name = item["name"]
    total = sum(int(f.get("size") or 0) for f in item["files"]) or 1
    done_base = 0
    for f in item["files"]:
        dest = os.path.join(SVC_TRAIN_PRETRAIN, item["local_dir"], f["filename"])
        if _svc_train_file_ok(item, f):
            done_base += int(f.get("size") or 0)
            continue
        urls = []
        if f.get("ms_remote"):
            urls.append(_SVC_TRAIN_MS + f["ms_remote"])
        urls.extend([
            _SVC_TRAIN_BASE + f["remote"],
            _SVC_TRAIN_MIRROR + f["remote"],
        ])
        size = int(f.get("size") or 0)
        start = done_base
        fname = f["filename"]
        emit_progress(1 + 98.0 * start / total, f"开始下载 {name} · {fname}")
        _download_file(urls, dest, timeout=120, expected_size=size,
                       on_progress=lambda frac, start=start, fname=fname: emit_progress(
                           1 + 98.0 * (start + frac * size) / total,
                           f"正在下载 {name} · {fname} {int(frac * 100)}%"))
        if size and fsize(dest) != size:
            try: os.remove(dest)
            except OSError: pass
            raise RuntimeError(f"大小校验失败：{name} / {fname}")
        done_base += size
    if not _svc_train_installed(item):
        raise RuntimeError(f"{name} 文件不完整，请检查磁盘空间后重试")
    emit_progress(100, f"下载完成：{name}")
    return {"ok": True, "message": f"已安装 So-VITS-SVC 训练底模：{name}", "id": item_id}


# ---------------------------------------------------------------------------
# RVC 运行底模（hubert_base / rmvpe）与本地模型（weights / indices）
# 底模全部放云端下载到 ~/SkyMS/resources/models/RVC/pretrain，不进 App。
# ---------------------------------------------------------------------------
RVC_ROOT = os.path.join(MODELS_ROOT, "RVC")
RVC_WEIGHTS = os.path.join(RVC_ROOT, "weights")
RVC_INDICES = os.path.join(RVC_ROOT, "indices")
RVC_PRETRAIN = os.path.join(RVC_ROOT, "pretrain")
RVC_TRAIN_ROOT = os.path.join(WORKSPACE, "output", "conversion", "training", "rvc")
_RVC_HF = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/"
_RVC_MIRROR = "https://hf-mirror.com/lj1995/VoiceConversionWebUI/resolve/main/"

def _rvc_urls(rel):
    return [_RVC_HF + rel, _RVC_MIRROR + rel]

RVC_ASSET_CATALOG = [
    {
        "id": "hubert_base", "name": "RVC HuBERT 编码器（hubert_base）",
        "desc": "RVC v1/v2 特征编码器（Transformers 格式，约 180 MiB）",
        "kind": "files",
        "files": [
            {"rel": "hubert_base/config.json", "size": 1492, "urls": _rvc_urls("hubert_base/config.json")},
            {"rel": "hubert_base/preprocessor_config.json", "size": 225, "urls": _rvc_urls("hubert_base/preprocessor_config.json")},
            {"rel": "hubert_base/pytorch_model.bin", "size": 189206711, "urls": _rvc_urls("hubert_base/pytorch_model.bin")},
        ],
    },
    {
        "id": "rmvpe", "name": "RVC RMVPE F0 预测器",
        "desc": "RVC 官方实时默认音高提取模型（rmvpe.pt，约 173 MiB）",
        "kind": "files",
        "files": [
            {"rel": "rmvpe.pt", "size": 181184272, "urls": _rvc_urls("rmvpe.pt")},
        ],
    },
]

def _rvc_asset_installed(item):
    for f in item.get("files") or []:
        p = os.path.join(RVC_PRETRAIN, f["rel"])
        if not os.path.isfile(p):
            return False
        exp = int(f.get("size") or 0)
        if exp and fsize(p) != exp:
            return False
    return True

def rvc_assets_list(a=None):
    rows = []
    for it in RVC_ASSET_CATALOG:
        installed = _rvc_asset_installed(it)
        total = sum(int(f.get("size") or 0) for f in it["files"])
        rows.append({
            "id": it["id"], "name": it["name"], "desc": it["desc"],
            "size": total, "installed": installed, "required": True,
            "path": os.path.join(RVC_PRETRAIN, "hubert_base" if it["id"] == "hubert_base" else "rmvpe.pt"),
        })
    return {"items": rows, "pretrain_dir": RVC_PRETRAIN}

def rvc_assets_download(a):
    item_id = str(a.get("id") or "").strip()
    item = next((it for it in RVC_ASSET_CATALOG if it["id"] == item_id), None)
    if not item:
        raise RuntimeError("未知的 RVC 底模：" + item_id)
    os.makedirs(RVC_PRETRAIN, exist_ok=True)
    if _rvc_asset_installed(item):
        return {"ok": True, "message": f"已安装 {item['name']}，无需重复下载", "id": item_id}
    files = item.get("files") or []
    total = sum(int(f.get("size") or 0) for f in files) or 1
    done = 0
    name = item["name"]
    for f in files:
        dest = os.path.join(RVC_PRETRAIN, f["rel"])
        ensure_parent(dest)
        expected = int(f.get("size") or 0)
        if os.path.isfile(dest) and (not expected or fsize(dest) == expected):
            done += expected
            continue
        def on_prog(frac, base=done, exp=expected):
            emit_progress(1 + (base + frac * exp) * 98.0 / total, f"正在下载 {name} · {int(frac * 100)}%")
        emit_progress(1 + done * 98.0 / total, f"开始下载 {name}")
        last_err = None
        for attempt in range(3):
            try:
                _download_file(f["urls"], dest, timeout=180, expected_size=expected, on_progress=on_prog)
                if expected and fsize(dest) != expected:
                    raise RuntimeError(f"大小校验失败：{f['rel']}（实际 {fsize(dest)} / 预期 {expected}）")
                last_err = None
                break
            except Exception as e:
                last_err = e
                try:
                    if os.path.exists(dest):
                        os.remove(dest)
                except OSError:
                    pass
                if attempt < 2:
                    time.sleep(1.5)
        if last_err is not None:
            raise last_err
        done += expected
    emit_progress(100, f"下载完成：{name}")
    return {"ok": True, "message": f"已安装 RVC 底模：{name}", "id": item_id}

# RVC 训练底模（v2 + F0 的 G/D 预训练权重与 mute 静音样本；训练时从云端下载）
RVC_TRAIN_PRETRAIN_CATALOG = [
    {
        "id": "train_v2_f0_40k", "required": False, "name": "RVC 训练底模 · v2 F0 40k",
        "desc": "按训练采样率选用（默认推荐 40k）；不装则从随机权重训练（f0G40k.pth + f0D40k.pth）",
        "kind": "files", "sr": "40k",
        "files": [
            {"rel": "pretrained_v2/f0G40k.pth", "remote": "pretrained_v2/f0G40k.pth", "size": 73106273},
            {"rel": "pretrained_v2/f0D40k.pth", "remote": "pretrained_v2/f0D40k.pth", "size": 142875703},
        ],
    },
    {
        "id": "train_v2_f0_48k", "required": False, "name": "RVC 训练底模 · v2 F0 48k",
        "desc": "按训练采样率选用（训练选 48k 时下载）；不装则从随机权重训练（f0G48k.pth + f0D48k.pth）",
        "kind": "files", "sr": "48k",
        "files": [
            {"rel": "pretrained_v2/f0G48k.pth", "remote": "pretrained_v2/f0G48k.pth", "size": 75465569},
            {"rel": "pretrained_v2/f0D48k.pth", "remote": "pretrained_v2/f0D48k.pth", "size": 142875703},
        ],
    },
    {
        "id": "train_v2_f0_32k", "required": False, "name": "RVC 训练底模 · v2 F0 32k",
        "desc": "按训练采样率选用（训练选 32k 时下载）；不装则从随机权重训练（f0G32k.pth + f0D32k.pth）",
        "kind": "files", "sr": "32k",
        "files": [
            {"rel": "pretrained_v2/f0G32k.pth", "remote": "pretrained_v2/f0G32k.pth", "size": 73950049},
            {"rel": "pretrained_v2/f0D32k.pth", "remote": "pretrained_v2/f0D32k.pth", "size": 142875703},
        ],
    },
    {
        "id": "train_mute", "required": True, "name": "RVC 训练静音样本（mute.zip）",
        "desc": "RVC 训练文件列表必需（必装；缺了无法开始训练，解压到训练目录 mute/）",
        "kind": "mute",
        "files": [
            {"rel": "mute.zip", "remote": "mute.zip", "size": 312273},
        ],
    },
]

def _rvc_train_installed(it):
    if it.get("kind") == "mute":
        need = [
            "mute/0_gt_wavs/mute40k.wav", "mute/0_gt_wavs/mute48k.wav", "mute/0_gt_wavs/mute32k.wav",
            "mute/1_16k_wavs/mute.wav", "mute/2a_f0/mute.wav.npy", "mute/2b-f0nsf/mute.wav.npy",
            "mute/3_feature256/mute.npy", "mute/3_feature768/mute.npy",
        ]
        return all(os.path.isfile(os.path.join(RVC_TRAIN_ROOT, n)) for n in need)
    return all(os.path.isfile(os.path.join(RVC_PRETRAIN, f["rel"])) for f in it["files"])

def rvc_train_pretrain_list(a=None):
    rows = []
    ordered = sorted(RVC_TRAIN_PRETRAIN_CATALOG, key=lambda it: (0 if it.get("required") else 1))
    for it in ordered:
        installed = _rvc_train_installed(it)
        if it.get("kind") == "mute":
            total = sum(int(f.get("size") or 0) for f in it["files"])
            path = os.path.join(RVC_TRAIN_ROOT, "mute")
            filename = "mute.zip"
        else:
            total = sum(int(f.get("size") or 0) for f in it["files"])
            path = os.path.join(RVC_PRETRAIN, os.path.dirname(it["files"][0]["rel"]))
            filename = " + ".join(os.path.basename(f["rel"]) for f in it["files"])
        rows.append({
            "id": it["id"], "name": it["name"], "desc": it["desc"],
            "filename": filename, "size": total, "installed": installed,
            "required": bool(it.get("required")), "path": path,
        })
    return {"items": rows, "pretrain_dir": RVC_PRETRAIN, "train_dir": RVC_TRAIN_ROOT}

def rvc_train_pretrain_download(a):
    item_id = str(a.get("id") or "").strip()
    item = next((it for it in RVC_TRAIN_PRETRAIN_CATALOG if it["id"] == item_id), None)
    if not item:
        raise RuntimeError("未知的 RVC 训练底模：" + item_id)
    if _rvc_train_installed(item):
        return {"ok": True, "message": f"已安装 {item['name']}，无需重复下载", "id": item_id}
    name = item["name"]
    if item.get("kind") == "mute":
        os.makedirs(RVC_TRAIN_ROOT, exist_ok=True)
        tmp = os.path.join(RVC_TRAIN_ROOT, ".download_mute.zip")
        emit_progress(1, "开始下载 " + name)
        try:
            _download_file(_rvc_urls("mute.zip"), tmp, timeout=120, expected_size=312273,
                           on_progress=lambda frac: emit_progress(1 + frac * 96.0, f"正在下载 {name} · {int(frac * 100)}%"))
            emit_progress(97, "正在解压 mute.zip…")
            with zipfile.ZipFile(tmp) as zf:
                zf.extractall(RVC_TRAIN_ROOT)
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
        if not _rvc_train_installed(item):
            raise RuntimeError("mute.zip 解压后文件不完整")
        emit_progress(100, "下载完成：" + name)
        return {"ok": True, "message": f"已安装 {name}", "id": item_id}
    total = sum(int(f.get("size") or 0) for f in item["files"]) or 1
    done = 0
    for f in item["files"]:
        dest = os.path.join(RVC_PRETRAIN, f["rel"])
        ensure_parent(dest)
        expected = int(f.get("size") or 0)
        if os.path.isfile(dest) and (not expected or fsize(dest) == expected):
            done += expected
            continue
        def on_prog(frac, base=done, exp=expected):
            emit_progress(1 + (base + frac * exp) * 98.0 / total, f"正在下载 {name} · {int(frac * 100)}%")
        last_err = None
        for attempt in range(3):
            try:
                _download_file(_rvc_urls(f["remote"]), dest, timeout=180, expected_size=expected, on_progress=on_prog)
                if expected and fsize(dest) != expected:
                    raise RuntimeError(f"大小校验失败：{f['rel']}")
                last_err = None
                break
            except Exception as e:
                last_err = e
                try:
                    if os.path.exists(dest):
                        os.remove(dest)
                except OSError:
                    pass
                if attempt < 2:
                    time.sleep(1.5)
        if last_err is not None:
            raise last_err
        done += expected
    emit_progress(100, "下载完成：" + name)
    return {"ok": True, "message": f"已安装 RVC 训练底模：{name}", "id": item_id}


def _rvc_list_models():
    weights = []
    if os.path.isdir(RVC_WEIGHTS):
        for fn in sorted(os.listdir(RVC_WEIGHTS)):
            if not fn.lower().endswith(".pth"):
                continue
            p = os.path.join(RVC_WEIGHTS, fn)
            if not os.path.isfile(p):
                continue
            stem = os.path.splitext(fn)[0]
            match = ""
            if os.path.isdir(RVC_INDICES):
                cands = [x for x in os.listdir(RVC_INDICES) if x.lower().endswith(".index") and ("trained" not in x.lower())]
                exact = next((x for x in cands if os.path.splitext(x)[0].lower() == stem.lower()), "")
                if not exact:
                    pref = [x for x in cands if stem.lower() in os.path.splitext(x)[0].lower()]
                    exact = sorted(pref)[0] if pref else ""
                match = exact
            weights.append({
                "id": fn, "engine": "rvc", "name": fn, "stem": stem,
                "size": fsize(p), "exists": True, "path": p, "default_index": match,
            })
    indices = []
    if os.path.isdir(RVC_INDICES):
        for fn in sorted(os.listdir(RVC_INDICES)):
            if not fn.lower().endswith(".index"):
                continue
            p = os.path.join(RVC_INDICES, fn)
            if os.path.isfile(p):
                indices.append({"id": fn, "name": fn, "size": fsize(p), "path": p})
    return weights, indices

def rvc_train_info(a=None):
    import subprocess
    exe = os.path.join(ROOT, "rvc-macos")
    bridge = os.path.join(ROOT, "app-src", "rvc_bridge.py")
    try:
        r = subprocess.run([exe, bridge, "train_info", "{}"], capture_output=True, text=True, timeout=60)
    except Exception as e:
        raise RuntimeError("读取 RVC 训练状态失败：" + str(e))
    obj = None
    for line in (r.stdout or "").splitlines():
        if line.startswith("@@JSON@@"):
            try:
                obj = json.loads(line[len("@@JSON@@"):])
            except Exception:
                pass
    if not isinstance(obj, dict):
        tail = ((r.stdout or "") + "\n" + (r.stderr or "")).strip().splitlines()
        raise RuntimeError("读取 RVC 训练状态失败：" + (" / ".join(tail[-4:]) if tail else "无输出"))
    return obj


def rvc_import(a):
    files = a.get("files") or ([a.get("file")] if a.get("file") else [])
    overwrite = bool(a.get("overwrite", True))
    os.makedirs(RVC_WEIGHTS, exist_ok=True)
    os.makedirs(RVC_INDICES, exist_ok=True)
    imported = []
    for src in files:
        src = os.path.abspath(os.path.expanduser(str(src)))
        if not os.path.isfile(src):
            raise RuntimeError("文件不存在：" + src)
        low = src.lower()
        if low.endswith(".pth"):
            dst = os.path.join(RVC_WEIGHTS, os.path.basename(src))
        elif low.endswith(".index"):
            dst = os.path.join(RVC_INDICES, os.path.basename(src))
        else:
            continue
        if os.path.abspath(dst) == src:
            imported.append(dst)
            continue
        if os.path.exists(dst) and not overwrite:
            raise RuntimeError("目标已存在：" + os.path.basename(dst))
        shutil.copy2(src, dst)
        imported.append(dst)
    if not imported:
        raise RuntimeError("未找到 .pth 或 .index 文件")
    return {"ok": True, "imported": imported}

def rvc_delete(a):
    item_id = str(a.get("id") or a.get("file") or "").strip()
    if ":" in item_id:
        kind, name = item_id.split(":", 1)
        base = RVC_WEIGHTS if kind == "weights" else RVC_INDICES
    else:
        name = item_id
        base = RVC_INDICES if name.lower().endswith(".index") else RVC_WEIGHTS
    if "/" in name or "\\" in name or name in ("", ".", ".."):
        raise RuntimeError("非法文件名")
    p = os.path.join(base, name)
    if not os.path.isfile(p):
        raise RuntimeError("模型文件不存在：" + name)
    trash_file(p)
    return {"ok": True, "deleted": name}


# ---------------------------------------------------------------------------
# 在线音色库（ModelScope / Hugging Face 镜像）：RVC 与 So-VITS-SVC 通用模型搜索
# ---------------------------------------------------------------------------
def _hub_kind(v):
    return "svc" if str(v or "").strip().lower() == "svc" else "rvc"


def _hub_source(v):
    return "hf" if str(v or "").strip().lower() == "hf" else "modelscope"


def _hub_check_repo(repo_id):
    import re
    rid = str(repo_id or "").strip().strip("/")
    if not rid or ".." in rid or not re.match(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$", rid):
        raise RuntimeError("无效的模型仓库：" + str(repo_id or ""))
    return rid


def _hub_safe_leaf(name):
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    if not base or base in (".", "..") or "/" in base or "\\" in base:
        raise RuntimeError("非法文件名：" + str(name or ""))
    return base


def _hub_is_gptsovits(*parts):
    s = " ".join(str(p or "") for p in parts).lower().replace("_", "-")
    return ("gpt-sovits" in s) or ("gptsovits" in s) or ("gpt sovits" in s)


def _hub_repo_relevant(kind, *parts):
    """只保留对应引擎的仓库，避免角色名搜索命中同名的画风 LoRA / 图像模型等。"""
    s = " ".join(str(p or "") for p in parts).lower()
    if _hub_is_gptsovits(s):
        return False
    if kind == "svc":
        return any(t in s for t in ("so-vits", "so_vits", "sovits", "svc4", "svc "))
    return any(t in s for t in ("rvc", "retrieval-based voice", "retrieval based voice"))


def _hub_search_ms(kind, q):
    default = "rvc" if kind == "rvc" else "so-vits-svc"
    body = {"Name": q or default, "PageNumber": 1, "PageSize": 40, "SortBy": "Default"}
    d = _ms_api_json("https://www.modelscope.cn/api/v1/dolphin/models", method="PUT", body=body, timeout=18)
    models = (((d.get("Data") or {}).get("Model") or {}).get("Models") or [])[:40]
    out = []
    for m in models:
        owner = str(m.get("Path") or "").strip().strip("/")
        name = str(m.get("Name") or "").strip()
        if not owner or not name:
            continue
        rid = owner + "/" + name
        if not _hub_repo_relevant(kind, rid, m.get("ChineseName"), m.get("Description")):
            continue
        out.append({
            "source": "modelscope", "source_label": "魔搭",
            "repo_id": rid,
            "name": str(m.get("ChineseName") or name),
            "desc": str(m.get("Description") or ""),
            "downloads": int(m.get("Downloads") or 0),
            "likes": int(m.get("Stars") or 0),
            "url": "https://www.modelscope.cn/models/" + rid,
        })
    return out


def _hub_search_hf(kind, q):
    import urllib.parse
    default = "rvc" if kind == "rvc" else "so-vits-svc"
    params = urllib.parse.urlencode({"search": q or default, "limit": 40, "sort": "downloads", "direction": -1})
    d = _ms_api_json("https://hf-mirror.com/api/models?" + params, timeout=18)
    out = []
    for m in d if isinstance(d, list) else []:
        rid = str(m.get("id") or "").strip()
        if not rid or "/" not in rid:
            continue
        tags = m.get("tags") if isinstance(m.get("tags"), list) else []
        if not _hub_repo_relevant(kind, rid, m.get("modelId"), " ".join(str(t) for t in tags)):
            continue
        out.append({
            "source": "hf", "source_label": "HF 镜像",
            "repo_id": rid,
            "name": str(m.get("modelId") or rid),
            "desc": "",
            "downloads": int(m.get("downloads") or 0),
            "likes": int(m.get("likes") or 0),
            "url": "https://huggingface.co/" + rid,
        })
    return out


def hub_search(a):
    from concurrent.futures import ThreadPoolExecutor
    kind = _hub_kind(a.get("kind"))
    q = str(a.get("q") or "").strip()
    warnings = []
    rows = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ("魔搭", ex.submit(_hub_search_ms, kind, q)),
            ("HF 镜像", ex.submit(_hub_search_hf, kind, q)),
        ]
        for label, fut in futs:
            try:
                rows.extend(fut.result())
            except Exception as e:
                warnings.append(f"{label}搜索失败：{e}")
    order = {"modelscope": 0, "hf": 1}
    rows.sort(key=lambda x: order.get(x.get("source"), 9))
    seen = set()
    uniq = []
    for r in rows:
        k = (r.get("source"), r.get("repo_id"))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    return {"results": uniq, "warning": "；".join(warnings)}


def _hub_repo_files(source, repo_id):
    import urllib.parse
    source = _hub_source(source)
    repo_id = _hub_check_repo(repo_id)
    repo = urllib.parse.quote(repo_id, safe="/")
    out = []
    if source == "modelscope":
        d = _ms_api_json(
            f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true",
            timeout=35)
        for f in (((d.get("Data") or {}).get("Files")) or []):
            typ = str(f.get("Type") or "").lower()
            pth = str(f.get("Path") or "").strip("/")
            if not pth or typ in ("tree", "directory"):
                continue
            out.append({"path": pth, "size": int(f.get("Size") or 0)})
    else:
        d = _ms_api_json(
            f"https://hf-mirror.com/api/models/{repo}/tree/main?recursive=true",
            timeout=35)
        for f in (d if isinstance(d, list) else []):
            if str(f.get("type") or "") != "file":
                continue
            pth = str(f.get("path") or "").strip("/")
            if pth:
                out.append({"path": pth, "size": int(f.get("size") or 0)})
    return out


def _hub_tokens(s):
    import re
    return [t for t in re.split(r"[^a-z0-9\u4e00-\u9fff]+", str(s or "").lower()) if len(t) >= 2]


def _hub_rvc_packages(files):
    pths = [f for f in files if f["path"].lower().endswith(".pth")]
    idxs = [f for f in files if f["path"].lower().endswith(".index")]
    zips = [f for f in files if f["path"].lower().endswith(".zip")]
    used_idx = set()
    packages = []
    for f in sorted(pths, key=lambda x: x["path"].lower()):
        pth = f["path"]
        stem = os.path.splitext(os.path.basename(pth))[0]
        cands = [x for x in idxs if x["path"] not in used_idx]
        pick = next((x for x in cands if os.path.splitext(os.path.basename(x["path"]))[0].lower() == stem.lower()), None)
        if not pick:
            same_dir = [x for x in cands if os.path.dirname(x["path"]).lower() == os.path.dirname(pth).lower()]
            if len(same_dir) == 1:
                pick = same_dir[0]
        if not pick:
            st = set(_hub_tokens(stem))
            scored = []
            for x in cands:
                bt = set(_hub_tokens(os.path.splitext(os.path.basename(x["path"]))[0]))
                if st and (st & bt):
                    scored.append((len(st & bt), len(x["path"]), x))
            if scored:
                scored.sort(key=lambda t: (-t[0], t[1]))
                pick = scored[0][2]
        if pick:
            used_idx.add(pick["path"])
        installed = os.path.isfile(os.path.join(RVC_WEIGHTS, _hub_safe_leaf(pth)))
        total = int(f.get("size") or 0) + (int(pick.get("size") or 0) if pick else 0)
        packages.append({
            "kind": "pth", "name": stem,
            "main": pth, "main_size": int(f.get("size") or 0),
            "index": pick["path"] if pick else "", "index_size": int(pick.get("size") or 0) if pick else 0,
            "archive": "", "archive_size": 0, "total_size": total,
            "installed": installed,
        })
    for z in sorted(zips, key=lambda x: x["path"].lower()):
        base = _hub_safe_leaf(z["path"])
        stem = os.path.splitext(base)[0]
        packages.append({
            "kind": "zip", "name": stem,
            "main": "", "main_size": 0, "index": "", "index_size": 0,
            "archive": z["path"], "archive_size": int(z.get("size") or 0),
            "total_size": int(z.get("size") or 0), "installed": False,
        })
    return packages


def _hub_svc_is_discriminator(path):
    """训练时同目录常带 D（判别器）权重，不能当推理模型下载。"""
    import re
    base = os.path.splitext(os.path.basename(path))[0].lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", base) if t]
    return any(t in ("d", "disc", "discriminator") for t in tokens)


def _hub_svc_packages(files):
    pths = [f for f in files if f["path"].lower().endswith(".pth") and not _hub_svc_is_discriminator(f["path"])]
    jsons = [f for f in files if f["path"].lower().endswith(".json")]
    pts = [f for f in files if f["path"].lower().endswith(".pt")]
    yamls = [f for f in files if f["path"].lower().endswith(".yaml")]
    packages = []
    for f in sorted(pths, key=lambda x: x["path"].lower()):
        pth = f["path"]
        stem = os.path.splitext(os.path.basename(pth))[0]
        d = os.path.dirname(pth)
        same_json = [j for j in jsons if os.path.dirname(j["path"]) == d]
        cfg = next((j for j in same_json if os.path.splitext(os.path.basename(j["path"]))[0].lower() == stem.lower()), None)
        if not cfg:
            cfg = next((j for j in same_json if "config" in os.path.basename(j["path"]).lower()), None)
        if not cfg:
            # 社区仓库常把配置命名为角色名（如 clara.json 配 clara_G_40000.pth）
            scored = []
            low_stem = stem.lower()
            for j in same_json:
                jstem = os.path.splitext(os.path.basename(j["path"]))[0].lower()
                if jstem == "configuration":
                    continue
                if low_stem == jstem:
                    score = 3
                elif low_stem.startswith(jstem + "_") or low_stem.startswith(jstem + "-"):
                    score = 2
                else:
                    score = len(set(_hub_tokens(stem)) & set(_hub_tokens(jstem)))
                if score > 0:
                    scored.append((score, -len(j["path"]), j))
            if scored:
                scored.sort(key=lambda t: (-t[0], t[1]))
                cfg = scored[0][2]
        if not cfg and len(same_json) == 1 and os.path.basename(same_json[0]["path"]).lower() != "configuration.json":
            cfg = same_json[0]
        if not cfg:
            cfg = next((j for j in jsons if os.path.basename(j["path"]).lower() == "config.json"), None)
        if not cfg:
            continue
        same_pt = [x for x in pts if os.path.dirname(x["path"]) == d]
        same_y = [x for x in yamls if os.path.dirname(x["path"]) == d]
        def _is_kmeans(path):
            b = os.path.basename(path).lower()
            return ("kmeans" in b) or ("cluster" in b)
        diff = next((x for x in same_pt if not _is_kmeans(x["path"]) and stem.lower() in os.path.splitext(os.path.basename(x["path"]))[0].lower()), None)
        if not diff:
            named = [x for x in same_pt if not _is_kmeans(x["path"]) and "diff" in os.path.basename(x["path"]).lower()]
            if len(named) == 1:
                diff = named[0]
        if not diff and len(same_pt) == 1 and same_y and not _is_kmeans(same_pt[0]["path"]):
            diff = same_pt[0]
        diff_cfg = None
        if diff:
            base_pt = os.path.splitext(os.path.basename(diff["path"]))[0].lower()
            diff_cfg = next((y for y in same_y if os.path.splitext(os.path.basename(y["path"]))[0].lower() == base_pt), None)
            if not diff_cfg:
                diff_cfg = next((y for y in same_y if "diffusion" in os.path.basename(y["path"]).lower()), None)
            if not diff_cfg and len(same_y) == 1:
                diff_cfg = same_y[0]
        installed = (os.path.isfile(os.path.join(SVC_MODELS, _hub_safe_leaf(pth).replace(".pth", ".pth"))) and
                     os.path.isfile(os.path.join(SVC_MODELS, stem + ".json")))
        total = int(f.get("size") or 0) + int(cfg.get("size") or 0)
        total += int(diff.get("size") or 0) if diff else 0
        total += int(diff_cfg.get("size") or 0) if diff_cfg else 0
        packages.append({
            "kind": "svc", "name": stem,
            "main": pth, "main_size": int(f.get("size") or 0),
            "config": cfg["path"], "config_size": int(cfg.get("size") or 0),
            "diff": diff["path"] if diff else "", "diff_size": int(diff.get("size") or 0) if diff else 0,
            "diff_config": diff_cfg["path"] if diff_cfg else "",
            "diff_config_size": int(diff_cfg.get("size") or 0) if diff_cfg else 0,
            "total_size": total, "installed": installed,
        })
    # 同名权重在不同目录时给显示名加目录前缀，避免列表混淆
    counts = {}
    for p in packages:
        counts[p["name"].lower()] = counts.get(p["name"].lower(), 0) + 1
    for p in packages:
        if counts.get(p["name"].lower(), 0) > 1:
            parent = os.path.basename(os.path.dirname(p["main"]))
            if parent:
                p["name"] = parent + "/" + p["name"]
    return packages


def hub_files(a):
    kind = _hub_kind(a.get("kind"))
    source = _hub_source(a.get("source"))
    repo_id = _hub_check_repo(a.get("repo_id"))
    try:
        files = _hub_repo_files(source, repo_id)
    except Exception as e:
        raise RuntimeError(f"读取仓库文件失败：{e}")
    packages = _hub_rvc_packages(files) if kind == "rvc" else _hub_svc_packages(files)
    total = len(packages)
    truncated = total > 600
    packages = packages[:600]
    warning = ""
    if not packages:
        warning = ("该仓库未发现可下载的 RVC 音色模型（.pth / .index / .zip）" if kind == "rvc"
                   else "该仓库未发现可下载的 So-VITS-SVC 模型包（需要同一目录下的 .pth + .json）")
    return {"packages": packages, "total_packages": total, "truncated": truncated,
            "file_count": len(files), "warning": warning}


def _hub_urls(source, repo_id, path):
    import urllib.parse
    repo = urllib.parse.quote(repo_id.strip("/"), safe="/")
    p = urllib.parse.quote(path.strip("/"), safe="/")
    if source == "hf":
        return [f"https://hf-mirror.com/{repo}/resolve/main/{p}",
                f"https://huggingface.co/{repo}/resolve/main/{p}"]
    q = urllib.parse.quote(path.strip("/"), safe="")
    return [f"https://www.modelscope.cn/models/{repo}/resolve/master/{p}",
            f"https://www.modelscope.cn/api/v1/models/{repo}/repo?FilePath={q}&Revision=master"]


def _hub_extract_rvc_zip(zip_path):
    os.makedirs(RVC_WEIGHTS, exist_ok=True)
    os.makedirs(RVC_INDICES, exist_ok=True)
    got_pth = 0
    got_idx = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            base = _hub_safe_leaf(info.filename)
            low = base.lower()
            if low.startswith("."):
                continue
            if low.endswith(".pth"):
                dst = os.path.join(RVC_WEIGHTS, base)
                got_pth += 1
            elif low.endswith(".index"):
                dst = os.path.join(RVC_INDICES, base)
                got_idx += 1
            else:
                continue
            if os.path.isfile(dst) and fsize(dst) == int(info.file_size or 0):
                continue
            tmp = dst + ".extract.tmp"
            with zf.open(info) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 1024 * 512)
            os.replace(tmp, dst)
    if got_pth <= 0:
        raise RuntimeError("压缩包内没有找到 .pth 权重文件")
    return got_pth, got_idx


def hub_download(a):
    kind = _hub_kind(a.get("kind"))
    source = _hub_source(a.get("source"))
    repo_id = _hub_check_repo(a.get("repo_id"))
    name_req = str(a.get("name") or "").strip()
    main_req = str(a.get("main") or "").strip()
    archive_req = str(a.get("archive") or "").strip()
    try:
        files = _hub_repo_files(source, repo_id)
    except Exception as e:
        raise RuntimeError(f"读取仓库文件失败：{e}")
    packages = _hub_rvc_packages(files) if kind == "rvc" else _hub_svc_packages(files)
    pkg = None
    if main_req:
        pkg = next((p for p in packages if p.get("main") == main_req), None)
    if pkg is None and archive_req:
        pkg = next((p for p in packages if p.get("archive") == archive_req), None)
    if pkg is None and name_req:
        pkg = next((p for p in packages if p.get("name") == name_req), None)
    if pkg is None:
        raise RuntimeError("仓库中找不到该模型包（仓库可能已更新），请重新点击“查看文件”")

    if kind == "rvc":
        if pkg["kind"] == "zip":
            os.makedirs(RVC_ROOT, exist_ok=True)
            archive = _hub_safe_leaf(pkg["archive"])
            tmp = os.path.join(RVC_ROOT, ".hub_" + archive + ".part")
            exp = int(pkg.get("archive_size") or 0)
            emit_progress(1, f"开始下载 {archive}")
            try:
                _download_file(_hub_urls(source, repo_id, pkg["archive"]), tmp, timeout=240, expected_size=exp,
                               on_progress=lambda f: emit_progress(1 + f * 92.0, f"正在下载 {archive} · {int(f * 100)}%"))
                if exp and fsize(tmp) != exp:
                    raise RuntimeError(f"大小校验失败：{archive}")
                emit_progress(95, "正在解压并归类 .pth / .index…")
                got_pth, got_idx = _hub_extract_rvc_zip(tmp)
            finally:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass
            emit_progress(100, "下载完成")
            msg = f"已下载并解压 RVC 模型包：{archive}（权重 {got_pth} 个" + (f"，索引 {got_idx} 个" if got_idx else "") + "）"
            return {"ok": True, "message": msg, "model": pkg["name"], "kind": "rvc"}
        jobs = [(pkg["main"], os.path.join(RVC_WEIGHTS, _hub_safe_leaf(pkg["main"])), int(pkg.get("main_size") or 0))]
        if pkg.get("index"):
            jobs.append((pkg["index"], os.path.join(RVC_INDICES, _hub_safe_leaf(pkg["index"])), int(pkg.get("index_size") or 0)))
        os.makedirs(RVC_WEIGHTS, exist_ok=True)
        os.makedirs(RVC_INDICES, exist_ok=True)
        total = sum(max(0, s) for _, _, s in jobs) or 1
        done = [0]
        for remote, dst, exp in jobs:
            if os.path.isfile(dst) and (exp <= 0 or fsize(dst) == exp):
                done[0] += exp
                continue
            def _cb(frac, _remote=remote, _dst=dst, _exp=exp, _done=done, _total=total):
                cur = _done[0] + (_exp * frac if _exp > 0 else 0)
                pct = 1 + min(97.0, cur * 96.0 / _total)
                emit_progress(pct, f"正在下载 {os.path.basename(_dst)} · {int(min(100, cur * 100 / _total))}%")
            _download_file(_hub_urls(source, repo_id, remote), dst, timeout=180, expected_size=exp, on_progress=_cb)
            if exp and os.path.isfile(dst) and fsize(dst) != exp:
                try: os.remove(dst)
                except OSError: pass
                raise RuntimeError("大小校验失败：" + os.path.basename(dst))
            done[0] += exp
        emit_progress(100, "下载完成")
        note = "（含检索索引）" if pkg.get("index") else "（未找到匹配的检索索引，可另选 .index 导入）"
        return {"ok": True, "message": f"已下载 RVC 模型：{pkg['name']} {note}", "model": _hub_safe_leaf(pkg["main"]), "kind": "rvc"}

    # So-VITS-SVC：主权重 + 同名配置；扩散模型放 diffusion/<stem>.pt，扩散配置放 <stem>.yaml
    stem = _hub_safe_leaf(pkg["main"]).replace(".pth", "")
    jobs = [(pkg["main"], os.path.join(SVC_MODELS, stem + ".pth"), int(pkg.get("main_size") or 0)),
            (pkg["config"], os.path.join(SVC_MODELS, stem + ".json"), int(pkg.get("config_size") or 0))]
    if pkg.get("diff"):
        jobs.append((pkg["diff"], os.path.join(SVC_DIFF, stem + ".pt"), int(pkg.get("diff_size") or 0)))
    if pkg.get("diff_config"):
        jobs.append((pkg["diff_config"], os.path.join(SVC_MODELS, stem + ".yaml"), int(pkg.get("diff_config_size") or 0)))
    if not os.path.isdir(SVC_MODELS):
        raise RuntimeError("找不到 So-VITS-SVC 模型目录")
    total = sum(max(0, s) for _, _, s in jobs) or 1
    done = [0]
    for remote, dst, exp in jobs:
        ensure_parent(dst)
        if os.path.isfile(dst) and (exp <= 0 or fsize(dst) == exp):
            done[0] += exp
            continue
        def _cb(frac, _dst=dst, _exp=exp, _done=done, _total=total):
            cur = _done[0] + (_exp * frac if _exp > 0 else 0)
            pct = 1 + min(97.0, cur * 96.0 / _total)
            emit_progress(pct, f"正在下载 {os.path.basename(_dst)} · {int(min(100, cur * 100 / _total))}%")
        _download_file(_hub_urls(source, repo_id, remote), dst, timeout=180, expected_size=exp, on_progress=_cb)
        if exp and os.path.isfile(dst) and fsize(dst) != exp:
            try: os.remove(dst)
            except OSError: pass
            raise RuntimeError("大小校验失败：" + os.path.basename(dst))
        done[0] += exp
    emit_progress(100, "下载完成")
    extra = "（含扩散模型）" if pkg.get("diff") else ""
    return {"ok": True, "message": f"已安装 So-VITS-SVC 模型：{stem}（权重 + 配置）{extra}", "model": stem + ".pth", "kind": "svc"}


def list_all():
    zh = read_json(MSST_ZH)
    items = []
    for cid, key, label in CATS:
        for name, desc in (zh.get(key) or {}).items():
            if name == "None":
                continue
            w = os.path.join(MSST_PRETRAIN, name)
            paths = zh.get("config_paths", {}).get(name) or []
            cfg_abs = [os.path.join(MSST, p) for p in paths]
            missing = [p for p, ap in zip(paths, cfg_abs) if not os.path.isfile(ap)]
            items.append({
                "id": cid + ":" + name,
                "engine": "msst",
                "name": name,
                "category": cid,
                "category_label": label,
                "desc": desc or "",
                "size": fsize(w),
                "exists": os.path.isfile(w),
                "configs": paths,
                "configs_ok": len(paths) > 0 and not missing,
                "missing_configs": missing,
                "type": zh.get("model_types", {}).get(name, ""),
                "main_track": str(zh.get("main_tracks", {}).get(name, "")),
                "path": w,
            })
    items.sort(key=lambda x: (x["category"], x["name"].lower()))

    svc_items = []
    if os.path.isdir(SVC_MODELS):
        for fn in sorted(os.listdir(SVC_MODELS)):
            if not fn.lower().endswith(".pth"):
                continue
            stem = os.path.splitext(fn)[0]
            p = os.path.join(SVC_MODELS, fn)
            jp = os.path.join(SVC_MODELS, stem + ".json")
            svc_items.append({
                "id": fn,
                "engine": "svc",
                "name": fn,
                "stem": stem,
                "size": fsize(p),
                "exists": os.path.isfile(p),
                "config": stem + ".json" if os.path.isfile(jp) else "",
                "config_ok": os.path.isfile(jp),
                "path": p,
            })

    diff_items = []
    if os.path.isdir(SVC_DIFF):
        for fn in sorted(os.listdir(SVC_DIFF)):
            if not fn.lower().endswith(".pt"):
                continue
            stem = os.path.splitext(fn)[0]
            p = os.path.join(SVC_DIFF, fn)
            yp = os.path.join(SVC_MODELS, stem + ".yaml")
            diff_items.append({
                "id": fn,
                "engine": "svc_diff",
                "name": fn,
                "stem": stem,
                "size": fsize(p),
                "exists": os.path.isfile(p),
                "config": stem + ".yaml" if os.path.isfile(yp) else "",
                "config_ok": os.path.isfile(yp),
                "path": p,
            })

    cluster_items = []
    if os.path.isdir(SVC_MODELS):
        for fn in sorted(os.listdir(SVC_MODELS)):
            low = fn.lower()
            if not (low.endswith(".pt") or low.endswith(".pkl")):
                continue
            p = os.path.join(SVC_MODELS, fn)
            if not os.path.isfile(p):
                continue
            cluster_items.append({
                "id": fn,
                "engine": "svc_cluster",
                "name": fn,
                "stem": os.path.splitext(fn)[0],
                "size": fsize(p),
                "exists": True,
                "path": p,
            })

    rvc_weights, rvc_indices = _rvc_list_models()
    return {
        "msst": items,
        "pymss": pymss_list(),
        "svc": svc_items,
        "diffusions": diff_items,
        "svc_clusters": cluster_items,
        "lyric": lyric_list(),
        "rvc_models": rvc_weights,
        "rvc_indices": rvc_indices,
        "paths": {
            "msst_pretrain": MSST_PRETRAIN,
            "msst_configs": MSST_CONFIGS,
            "pymss_models": PYMSS_MODELS,
            "svc_models": SVC_MODELS,
            "svc_diffusion": SVC_DIFF,
            "lyric_root": LYRIC_ROOT,
            "rvc_weights": RVC_WEIGHTS,
            "rvc_indices": RVC_INDICES,
            "rvc_pretrain": RVC_PRETRAIN,
            "tela_models": TELA_MODELS,
            "tela_runtime": TELA_RUNTIME,
        },
    }


def msst_import(a):
    src_w = a.get("weight", "")
    src_cfg = a.get("config", "")
    src_fast = a.get("fast_config", "")
    if not src_w or not os.path.isfile(src_w):
        raise RuntimeError("请选择 MSST 模型权重文件（.ckpt/.chpt）")
    if not src_cfg or not os.path.isfile(src_cfg):
        raise RuntimeError("请选择 MSST 配置文件（.yaml）")
    if src_fast and not os.path.isfile(src_fast):
        raise RuntimeError("fast 配置文件不存在")
    cat = a.get("category", "vocal")
    if cat not in CAT_IDS:
        raise RuntimeError("未知的模型分类")
    name = (a.get("name") or os.path.basename(src_w)).strip()
    if not name:
        raise RuntimeError("模型文件名不能为空")
    if not name.lower().endswith((".ckpt", ".chpt")):
        raise RuntimeError("MSST 权重必须是 .ckpt 或 .chpt 文件")
    if "/" in name or "\\" in name:
        raise RuntimeError("模型文件名不能包含路径分隔符")
    overwrite = bool(a.get("overwrite"))
    dst_w = os.path.join(MSST_PRETRAIN, name)
    if os.path.exists(dst_w) and not overwrite:
        raise RuntimeError(f"模型已存在：{name}。如需替换请勾选“覆盖已有文件”")

    os.makedirs(MSST_PRETRAIN, exist_ok=True)
    os.makedirs(MSST_CONFIGS, exist_ok=True)
    # Copy weight
    if os.path.abspath(src_w) != os.path.abspath(dst_w):
        shutil.copy2(src_w, dst_w)

    # Copy configs; keep original config basenames where possible.
    config_rel = []
    cfg_sources = [src_cfg] + ([src_fast] if src_fast else [])
    for idx, sp in enumerate(cfg_sources):
        base = os.path.basename(sp)
        dst_c = os.path.join(MSST_CONFIGS, base)
        if os.path.exists(dst_c) and os.path.abspath(sp) != os.path.abspath(dst_c):
            if not overwrite:
                # Avoid clobbering another model's config file.
                dst_c = unique_path(MSST_CONFIGS, base)
            else:
                # If overwriting, only overwrite when this config belongs to the target model.
                existing = read_json(MSST_ZH)
                used_by = []
                for m, ps in (existing.get("config_paths") or {}).items():
                    if any(os.path.normpath(os.path.join(MSST, p)) == os.path.normpath(dst_c) for p in ps):
                        used_by.append(m)
                if any(m != name for m in used_by):
                    dst_c = unique_path(MSST_CONFIGS, base)
        if os.path.abspath(sp) != os.path.abspath(dst_c):
            shutil.copy2(sp, dst_c)
        config_rel.append("configs/" + os.path.basename(dst_c))

    zh = read_json(MSST_ZH)
    en = read_json(MSST_EN)
    desc = a.get("description", "") or ""
    mtype = a.get("type", "mel_band_roformer") or "mel_band_roformer"
    main_track = a.get("main_track", "vocals") or "vocals"
    for obj in (zh, en):
        for _, key, _ in CATS:
            d = obj.setdefault(key, {})
            d.pop(name, None)
        obj.setdefault(CAT_KEYS[cat], {})[name] = desc
        obj.setdefault("config_paths", {})[name] = config_rel
        obj.setdefault("model_types", {})[name] = mtype
        obj.setdefault("main_tracks", {})[name] = main_track
    write_json(MSST_ZH, zh)
    write_json(MSST_EN, en)
    return {"ok": True, "message": f"已导入 MSST 模型：{name}（{dict((c[0], c[2]) for c in CATS)[cat]}）", "name": name}


def _zip_write_text(zf, name, text):
    zi = zipfile.ZipInfo(name)
    zi.compress_type = zipfile.ZIP_STORED
    zf.writestr(zi, text)


def msst_export(a):
    model = a.get("model", "")
    dest = a.get("dest", "")
    if not model or not dest:
        raise RuntimeError("缺少模型或导出目录")
    w = os.path.join(MSST_PRETRAIN, model)
    if not os.path.isfile(w):
        raise RuntimeError(f"找不到模型文件：{model}")
    os.makedirs(dest, exist_ok=True)
    stem = os.path.splitext(model)[0]
    out_zip = unique_path(dest, stem + "_MSST.zip")
    zh = read_json(MSST_ZH)
    configs = zh.get("config_paths", {}).get(model) or []
    copied = []
    meta = {
        "engine": "msst",
        "name": model,
        "category": next((cid for cid, key, _ in CATS if model in (zh.get(key) or {})), "other"),
        "type": zh.get("model_types", {}).get(model, ""),
        "main_track": str(zh.get("main_tracks", {}).get(model, "")),
        "description": next((d for _, key, _ in CATS for m, d in (zh.get(key) or {}).items() if m == model), ""),
        "weight": model,
        "config_paths": [],
    }
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.write(w, model)
        for p in configs:
            src = os.path.join(MSST, p)
            if os.path.isfile(src):
                rel = os.path.normpath(p)
                if rel.startswith("..") or os.path.isabs(rel):
                    rel = os.path.join("configs", os.path.basename(src))
                zf.write(src, rel.replace("\\", "/"))
                copied.append(rel.replace("\\", "/"))
        meta["config_paths"] = copied
        _zip_write_text(zf, "metadata.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return {"ok": True, "message": f"已导出模型包：{out_zip}", "path": out_zip}

def msst_delete(a):
    model = a.get("model", "")
    if not model or model == "None":
        raise RuntimeError("无效的模型名")
    zh = read_json(MSST_ZH)
    en = read_json(MSST_EN)
    if not any(model in (obj.get(key) or {}) for obj in (zh, en) for _, key, _ in CATS):
        raise RuntimeError(f"模型不存在：{model}")
    # configs owned only by this model can be removed after catalog update
    all_cfgs = set()
    for obj in (zh, en):
        for _, key, _ in CATS:
            for m in (obj.get(key) or {}):
                if m == model or m == "None":
                    continue
                for p in (obj.get("config_paths", {}).get(m) or []):
                    all_cfgs.add(os.path.normpath(os.path.join(MSST, p)))
    own_cfgs = []
    for obj in (zh, en):
        for p in (obj.get("config_paths", {}).get(model) or []):
            ap = os.path.normpath(os.path.join(MSST, p))
            if ap not in all_cfgs and os.path.isfile(ap):
                own_cfgs.append(ap)
    for obj in (zh, en):
        for _, key, _ in CATS:
            (obj.get(key) or {}).pop(model, None)
        for k in ("config_paths", "model_types", "main_tracks"):
            (obj.get(k) or {}).pop(model, None)
    write_json(MSST_ZH, zh)
    write_json(MSST_EN, en)
    trash_file(os.path.join(MSST_PRETRAIN, model))
    for cp in dict.fromkeys(own_cfgs):
        trash_file(cp)
    return {"ok": True, "message": f"已删除 MSST 模型：{model}（文件已移到废纸篓）"}


def svc_import(a):
    src_w = a.get("weight", "")
    src_j = a.get("config", "")
    src_d = a.get("diffusion", "")
    src_y = a.get("diff_config", "")
    if not src_w or not os.path.isfile(src_w):
        raise RuntimeError("请选择 So-VITS-SVC 模型权重文件（.pth）")
    if not src_j or not os.path.isfile(src_j):
        # Try sibling json with same stem
        guess = os.path.splitext(src_w)[0] + ".json"
        if os.path.isfile(guess):
            src_j = guess
        else:
            raise RuntimeError("So-VITS-SVC 模型需要配套的 .json 配置文件")
    name = (a.get("name") or os.path.basename(src_w)).strip()
    if not name.lower().endswith(".pth"):
        name += ".pth"
    if "/" in name or "\\" in name:
        raise RuntimeError("模型文件名不能包含路径分隔符")
    stem = os.path.splitext(name)[0]
    overwrite = bool(a.get("overwrite"))
    dst_w = os.path.join(SVC_MODELS, name)
    dst_j = os.path.join(SVC_MODELS, stem + ".json")
    if os.path.exists(dst_w) and not overwrite:
        raise RuntimeError(f"模型已存在：{name}。如需替换请勾选“覆盖已有文件”")
    if not os.path.isdir(SVC_MODELS):
        raise RuntimeError("找不到 So-VITS-SVC 模型目录")
    if os.path.abspath(src_w) != os.path.abspath(dst_w):
        shutil.copy2(src_w, dst_w)
    if os.path.abspath(src_j) != os.path.abspath(dst_j):
        shutil.copy2(src_j, dst_j)
    if src_d:
        if not os.path.isfile(src_d):
            raise RuntimeError("扩散模型文件不存在")
        if not os.path.isdir(SVC_DIFF):
            os.makedirs(SVC_DIFF, exist_ok=True)
        dbase = os.path.basename(src_d)
        ddst = os.path.join(SVC_DIFF, dbase)
        if os.path.exists(ddst) and not overwrite and os.path.abspath(src_d) != os.path.abspath(ddst):
            ddst = unique_path(SVC_DIFF, dbase)
        if os.path.abspath(src_d) != os.path.abspath(ddst):
            shutil.copy2(src_d, ddst)
        if src_y:
            if not os.path.isfile(src_y):
                raise RuntimeError("扩散配置文件不存在")
            ybase = os.path.basename(src_y)
            ydst = os.path.join(SVC_MODELS, ybase)
            if os.path.exists(ydst) and not overwrite and os.path.abspath(src_y) != os.path.abspath(ydst):
                ydst = unique_path(SVC_MODELS, ybase)
            if os.path.abspath(src_y) != os.path.abspath(ydst):
                shutil.copy2(src_y, ydst)
    return {"ok": True, "message": f"已导入 So-VITS-SVC 模型：{name}"}


def svc_export(a):
    model = a.get("model", "")
    dest = a.get("dest", "")
    if not model or not dest:
        raise RuntimeError("缺少模型或导出目录")
    w = os.path.join(SVC_MODELS, model)
    if not os.path.isfile(w):
        raise RuntimeError(f"找不到模型文件：{model}")
    stem = os.path.splitext(model)[0]
    jp = os.path.join(SVC_MODELS, stem + ".json")
    dp = os.path.join(SVC_DIFF, stem + ".pt")
    yp = os.path.join(SVC_MODELS, stem + ".yaml")
    os.makedirs(dest, exist_ok=True)
    out_zip = unique_path(dest, stem + "_SVC.zip")
    meta = {"engine": "svc", "name": model, "weight": model, "config": "", "diffusion": "", "diff_config": ""}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.write(w, model)
        if os.path.isfile(jp):
            zf.write(jp, stem + ".json"); meta["config"] = stem + ".json"
        if os.path.isfile(dp):
            rel = "diffusion/" + os.path.basename(dp)
            zf.write(dp, rel); meta["diffusion"] = rel
        if os.path.isfile(yp):
            rel = "configs/" + os.path.basename(yp)
            zf.write(yp, rel); meta["diff_config"] = rel
        _zip_write_text(zf, "metadata.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return {"ok": True, "message": f"已导出模型包：{out_zip}", "path": out_zip}

def svc_delete(a):
    model = a.get("model", "")
    if not model or not model.lower().endswith(".pth"):
        raise RuntimeError("无效的 So-VITS-SVC 模型")
    w = os.path.join(SVC_MODELS, model)
    stem = os.path.splitext(model)[0]
    jp = os.path.join(SVC_MODELS, stem + ".json")
    if not os.path.isfile(w) and not os.path.isfile(jp):
        raise RuntimeError(f"模型不存在：{model}")
    trash_file(w)
    trash_file(jp)
    return {"ok": True, "message": f"已删除 So-VITS-SVC 模型：{model}（文件已移到废纸篓）"}


def diff_export(a):
    model = a.get("model", "")
    dest = a.get("dest", "")
    if not model or not dest:
        raise RuntimeError("缺少扩散模型或导出目录")
    p = os.path.join(SVC_DIFF, model)
    if not os.path.isfile(p):
        raise RuntimeError(f"找不到扩散模型：{model}")
    stem = os.path.splitext(model)[0]
    yp = os.path.join(SVC_MODELS, stem + ".yaml")
    os.makedirs(dest, exist_ok=True)
    out_zip = unique_path(dest, stem + "_diffusion.zip")
    meta = {"engine": "diff", "name": model, "weight": model, "config": ""}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.write(p, model)
        if os.path.isfile(yp):
            zf.write(yp, stem + ".yaml"); meta["config"] = stem + ".yaml"
        _zip_write_text(zf, "metadata.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return {"ok": True, "message": f"已导出模型包：{out_zip}", "path": out_zip}

def diff_delete(a):
    model = a.get("model", "")
    if not model or not model.lower().endswith(".pt"):
        raise RuntimeError("无效的扩散模型")
    p = os.path.join(SVC_DIFF, model)
    stem = os.path.splitext(model)[0]
    yp = os.path.join(SVC_MODELS, stem + ".yaml")
    if not os.path.isfile(p) and not os.path.isfile(yp):
        raise RuntimeError(f"扩散模型不存在：{model}")
    trash_file(p)
    trash_file(yp)
    return {"ok": True, "message": f"已删除扩散模型：{model}（文件已移到废纸篓）"}


def cluster_export(a):
    model = a.get("model", "")
    dest = a.get("dest", "")
    if not model or not dest:
        raise RuntimeError("缺少聚类模型或导出目录")
    low = model.lower()
    if not (low.endswith(".pt") or low.endswith(".pkl")):
        raise RuntimeError("无效的聚类模型")
    p = os.path.join(SVC_MODELS, model)
    if not os.path.isfile(p):
        raise RuntimeError(f"找不到聚类模型：{model}")
    stem = os.path.splitext(model)[0]
    os.makedirs(dest, exist_ok=True)
    out_zip = unique_path(dest, stem + "_cluster.zip")
    meta = {"engine": "cluster", "name": model, "weight": model}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.write(p, model)
        _zip_write_text(zf, "metadata.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return {"ok": True, "message": f"已导出模型包：{out_zip}", "path": out_zip}


def cluster_delete(a):
    model = a.get("model", "")
    low = model.lower()
    if not model or not (low.endswith(".pt") or low.endswith(".pkl")):
        raise RuntimeError("无效的聚类模型")
    p = os.path.join(SVC_MODELS, model)
    if not os.path.isfile(p):
        raise RuntimeError(f"聚类模型不存在：{model}")
    trash_file(p)
    return {"ok": True, "message": f"已删除聚类模型：{model}（文件已移到废纸篓）"}


def _safe_extract_zip(zf, dest):
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        if not name or name.startswith("/") or any(part == ".." for part in name.split("/")):
            raise RuntimeError("模型包内包含非法路径")
        target = os.path.join(dest, name)
        if info.is_dir():
            os.makedirs(target, exist_ok=True)
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def zip_import(a):
    zpath = a.get("path", "")
    if not zpath or not os.path.isfile(zpath):
        raise RuntimeError("请选择模型包（.zip）")
    overwrite = bool(a.get("overwrite"))
    tmp = tempfile.mkdtemp(prefix="skyms_import_")
    try:
        try:
            with zipfile.ZipFile(zpath) as zf:
                _safe_extract_zip(zf, tmp)
        except zipfile.BadZipFile:
            raise RuntimeError("不是有效的 zip 模型包")
        meta = {}
        mp = os.path.join(tmp, "metadata.json")
        if os.path.isfile(mp):
            try:
                meta = json.load(open(mp, encoding="utf-8"))
            except Exception:
                meta = {}
        files = []
        for root, _, fs in os.walk(tmp):
            for fn in fs:
                rel = os.path.relpath(os.path.join(root, fn), tmp).replace("\\", "/")
                if rel != "metadata.json":
                    files.append(rel)
        engine = str(a.get("engine") or meta.get("engine") or "")
        exts = {os.path.splitext(f)[1].lower() for f in files}
        if not engine:
            if ".ckpt" in exts or ".chpt" in exts:
                engine = "msst"
            elif ".pth" in exts:
                engine = "svc"
            elif ".pt" in exts:
                engine = "diff"
        def find_ext(*e):
            return [os.path.join(tmp, f) for f in files if os.path.splitext(f)[1].lower() in e]
        def meta_path(key):
            v = str(meta.get(key) or "")
            if not v:
                return ""
            p = os.path.join(tmp, v)
            return p if os.path.isfile(p) else ""

        if engine == "msst":
            wabs = meta_path("weight")
            if not wabs:
                cand = find_ext(".ckpt", ".chpt")
                if not cand:
                    raise RuntimeError("模型包中找不到 MSST 权重（.ckpt/.chpt）")
                wabs = cand[0]
            cfgs = [p for p in (meta_path(r) for r in (meta.get("config_paths") or [])) if p]
            if not cfgs:
                cfgs = sorted(find_ext(".yaml", ".yml"))
            if not cfgs:
                raise RuntimeError("模型包中找不到 MSST 配置文件（.yaml）")
            payload = {
                "weight": wabs, "config": cfgs[0], "fast_config": cfgs[1] if len(cfgs) > 1 else "",
                "category": meta.get("category", "vocal"),
                "type": meta.get("type", "mel_band_roformer"),
                "main_track": str(meta.get("main_track", "vocals")),
                "description": meta.get("description", ""),
                "overwrite": overwrite,
            }
            if a.get("name"):
                payload["name"] = a["name"]
            res = msst_import(payload)
            res["message"] = "已从模型包导入 " + res.get("message", "")
            return res

        if engine == "svc":
            wabs = meta_path("weight")
            if not wabs:
                cand = find_ext(".pth")
                if not cand:
                    raise RuntimeError("模型包中找不到 So-VITS-SVC 权重（.pth）")
                wabs = cand[0]
            jwt = meta_path("config")
            if not jwt:
                cand = find_ext(".json")
                if not cand:
                    raise RuntimeError("模型包中找不到 So-VITS-SVC 配置（.json）")
                jwt = cand[0]
            payload = {"weight": wabs, "config": jwt, "overwrite": overwrite}
            dp = meta_path("diffusion")
            if not dp:
                cand = find_ext(".pt")
                if cand:
                    dp = cand[0]
            if dp:
                payload["diffusion"] = dp
            yp = meta_path("diff_config")
            if not yp:
                cand = find_ext(".yaml", ".yml")
                if cand:
                    yp = cand[0]
            if yp:
                payload["diff_config"] = yp
            if a.get("name"):
                payload["name"] = a["name"]
            res = svc_import(payload)
            res["message"] = "已从模型包导入 " + res.get("message", "")
            return res

        if engine == "diff":
            wabs = meta_path("weight")
            if not wabs:
                cand = find_ext(".pt")
                if not cand:
                    raise RuntimeError("模型包中找不到扩散模型权重（.pt）")
                wabs = cand[0]
            yabs = meta_path("config")
            if not yabs:
                cand = find_ext(".yaml", ".yml")
                if cand:
                    yabs = cand[0]
            name = (a.get("name") or os.path.basename(wabs)).strip()
            if not name.lower().endswith(".pt"):
                name += ".pt"
            if "/" in name or "\\" in name:
                raise RuntimeError("模型文件名不能包含路径分隔符")
            stem = os.path.splitext(name)[0]
            dst = os.path.join(SVC_DIFF, name)
            if os.path.exists(dst) and not overwrite:
                raise RuntimeError(f"扩散模型已存在：{name}。如需替换请勾选“覆盖已有文件”")
            os.makedirs(SVC_DIFF, exist_ok=True)
            shutil.copy2(wabs, dst)
            if yabs:
                os.makedirs(SVC_MODELS, exist_ok=True)
                shutil.copy2(yabs, os.path.join(SVC_MODELS, stem + ".yaml"))
            return {"ok": True, "message": f"已从模型包导入扩散模型：{name}"}
        raise RuntimeError("无法识别模型包类型")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



# ---------------------------------------------------------------------------
# Tela (MiniMax-H3) 运行时与模型目录
# App 只内置轻量桥接；Tela 可执行文件、ffmpeg/ffprobe、H3 权重与 Depth-Anything 全部放用户目录并云端下载。
# ---------------------------------------------------------------------------
TELA_RUNTIME = os.path.join(WORKSPACE, "resources", "runtime", "tela")
TELA_BIN = os.path.join(TELA_RUNTIME, "bin", "tela")
TELA_MODELS = os.path.join(MODELS_ROOT, "Tela")
TELA_DIT = os.path.join(TELA_MODELS, "diffusion_models")
TELA_TEXT = os.path.join(TELA_MODELS, "text_encoders")
TELA_VAE = os.path.join(TELA_MODELS, "vae")
TELA_CONTROLNET = os.path.join(TELA_MODELS, "controlnet")
TELA_LORAS = os.path.join(TELA_MODELS, "loras")
TELA_DEPTH = os.path.join(TELA_MODELS, "depth_anything_v2")

_TELA_RELEASE_BASE = "https://github.com/skyone-code/SkyMS/releases/download/tela-v0.5.25-sm75/"
_TELA_RELEASE_MIRROR = "https://gitee.com/skyone021396/SkyMS/releases/download/tela-v0.5.25-sm75/"
_TELA_BUNDLE_NAME = "tela-macos-sm75-v0.5.25.tar.gz"
_TELA_FFMPEG_URLS = [
    "https://github.com/eugeneware/ffmpeg-static/releases/download/b6.1.1/ffmpeg-darwin-x64.gz",
]
_TELA_FFPROBE_URLS = [
    "https://github.com/eugeneware/ffmpeg-static/releases/download/b6.1.1/ffprobe-darwin-x64.gz",
]


def _ms_url(repo, remote):
    return f"https://www.modelscope.cn/models/{repo}/resolve/master/{remote}"


def _hf_urls(repo, remote, mirrors=True, ms=False):
    urls = []
    if ms:
        urls.append(_ms_url(repo, remote))
    urls.append(f"https://huggingface.co/{repo}/resolve/main/{remote}")
    if mirrors:
        urls.append(f"{HF_MIRROR}{repo}/resolve/main/{remote}")
    return urls


def _tela_model(repo, remote, rel, size, ms=False):
    return {"rel": rel, "size": int(size), "urls": _hf_urls(repo, remote, ms=ms)}


TELA_MODEL_CATALOG = [
    {
        "id": "h3_int4_fl2va",
        "name": "H3 INT4 · FL2VA 主模型",
        "category": "dit",
        "category_label": "必装",
        "desc": "文生视频 / 图生视频 / 首尾帧 / 续写用 DiT（INT4 W4A8，约 11.0 GiB）；8GB 显卡推荐。",
        "required": True,
        "files": [
            _tela_model("sfumato-ai/MiniMax-H3-INT4", "dit/minimax-h3-fl2va-int4.safetensors",
                        "diffusion_models/minimax-h3-fl2va-int4.safetensors", 11773627872),
        ],
    },
    {
        "id": "h3_int4_ref2va",
        "name": "H3 INT4 · Ref2VA 主模型",
        "category": "dit",
        "category_label": "可选 · 参考生视频/配音",
        "desc": "参考生视频 / 配音用 DiT（INT4 W4A8，约 11.0 GiB）；只用文生/图生视频可不装，多参考与角色一致性推荐。",
        "required": False,
        "files": [
            _tela_model("sfumato-ai/MiniMax-H3-INT4", "dit/minimax-h3-ref2va-int4.safetensors",
                        "diffusion_models/minimax-h3-ref2va-int4.safetensors", 11773627872),
        ],
    },
    {
        "id": "h3_int4_text",
        "name": "Qwen3-VL 32B 文本编码器（INT4）",
        "category": "text",
        "category_label": "必装",
        "desc": "H3 提示词 / 参考图编码器（约 13.7 GiB），INT4 量化版。",
        "required": True,
        "files": [
            _tela_model("sfumato-ai/MiniMax-H3-INT4", "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                        "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors", 14725124160),
        ],
    },
    {
        "id": "h3_video_vae",
        "name": "H3 视频 VAE（INT8 ConvRot）",
        "category": "vae",
        "category_label": "必装",
        "desc": "H3 视频 latent 编解码 VAE（约 2.6 GiB）。",
        "required": True,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                        "vae/minimax_h3_video_vae_int8_convrot.safetensors", 2811065184, ms=True),
        ],
    },
    {
        "id": "h3_audio_vae",
        "name": "H3 音频 VAE（BigVGAN FP32）",
        "category": "vae",
        "category_label": "必装",
        "desc": "H3 同步音频生成 / 解码 VAE（约 577 MiB）。",
        "required": True,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors",
                        "vae/minimax_h3_audio_vae_fp32.safetensors", 605254808, ms=True),
        ],
    },
    {
        "id": "h3_controlnet_union2",
        "name": "H3 Fun ControlNet-Union 2.0（INT8）",
        "category": "control",
        "category_label": "可选 · 结构控制",
        "desc": "Depth-Anything-V2 人脸白模 / 深度图 / 姿态结构控制用（约 4.2 GiB）；仅支持单窗口渲染。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors",
                        "controlnet/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors", 4531220608, ms=True),
        ],
    },
    {
        "id": "h3_turbo_lora_8step",
        "name": "H3 FL2VA Turbo 8 步加速 LoRA",
        "category": "lora",
        "category_label": "可选 · 加速",
        "desc": "8 步快速采样 LoRA（约 1.8 GiB）；需要配合 8 步调度 / euler 使用。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                        "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", 1956193000, ms=True),
        ],
    },
    {
        "id": "h3_image_int8",
        "name": "H3-Image 主模型（INT8 · 16MP 生图）",
        "category": "dit",
        "category_label": "可选 · 生图",
        "desc": "MiniMax-H3-Image 原生 8–16MP 生图 DiT（INT8，约 19.5 GiB）；不装也可用 Ref2VA 生单帧图。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3-Image", "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                        "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", 20979314802),
        ],
    },
    {
        "id": "h3_image_vae_ostris",
        "name": "Ostris 2D 生图 VAE（FP16）",
        "category": "vae",
        "category_label": "可选 · 生图",
        "desc": "生图专用 2D VAE（约 1.09 GiB）；消除 16px 接缝，画质更好，未装时自动回退官方 VAE。",
        "required": False,
        "files": [
            _tela_model("ostris/ostris_h3_image_vae", "ostris_h3_image_vae_fp16.safetensors",
                        "vae/ostris_h3_image_vae_fp16.safetensors", 1168505512),
        ],
    },
    {
        "id": "viggle_remake_swap_int4",
        "name": "Viggle Remake · 换角色模型（INT4）",
        "category": "dit",
        "category_label": "可选 · Viggle Remake",
        "desc": "角色替换 / 动作迁移工作台用 6 步主模型（约 11.0 GiB，自动配合 Remake 模式）。",
        "required": False,
        "files": [
            _tela_model("sfumato-ai/Viggle-Remake-INT4", "dit/viggle-remake-swap-int4.safetensors",
                        "diffusion_models/viggle-remake-swap-int4.safetensors", 11773627872),
        ],
    },
    {
        "id": "viggle_remake_edit_int4",
        "name": "Viggle Remake · 视频编辑模型（INT4）",
        "category": "dit",
        "category_label": "可选 · Viggle Remake",
        "desc": "Viggle Remake 视频编辑（局部 / 指令修改画面）用 6 步主模型（约 11.0 GiB）。",
        "required": False,
        "files": [
            _tela_model("sfumato-ai/Viggle-Remake-INT4", "dit/viggle-remake-edit-int4.safetensors",
                        "diffusion_models/viggle-remake-edit-int4.safetensors", 11773627872),
        ],
    },
    {
        "id": "taeh3_preview_int8",
        "name": "TAEH3 实时多帧预览解码器（INT8 · 约 9.9 MB）",
        "category": "vae",
        "category_label": "可选 · 实时预览",
        "desc": "tela 0.5.22+ 原生实时多帧预览解码器（约 9.9 MB，放入 vae_approx/）；装好后 Tela 设置里的采样实时预览可选 auto / TAEH3 12fps / 24fps，未装时自动回退 linear 不联网。",
        "required": False,
        "files": [
            _tela_model("sfumato-ai/TAEH3", "taeh3_decoder_int8.safetensors",
                        "vae_approx/taeh3_decoder_int8.safetensors", 0),
        ],
    },
    {
        "id": "qwen3vl_int8",
        "name": "Qwen3-VL 32B 文本编码器（INT8 · 满血版）",
        "category": "text",
        "category_label": "可选 · 文本编码器变体",
        "desc": "经典 INT8 ConvRot 编码器（约 25.3 GiB）；体积比 INT4 大，画质与兼容性优先时可选。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27141342152, ms=True),
        ],
    },
    {
        "id": "h3_video_vae_fp16",
        "name": "H3 视频 VAE（FP16 · 无损解码/高质量编码）",
        "category": "vae",
        "category_label": "可选 · 画质",
        "desc": "独立 FP16 视频 VAE（约 4.9 GiB），支持 vae-video-enc=fp16 与 v0.5.22+ 原生零量化 FP16 视频解码；未装默认用 INT8。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors",
                        "vae/minimax_h3_video_vae_fp16.safetensors", 5207808496, ms=True),
        ],
    },
    {
        "id": "h3_int8_ref2va",
        "name": "H3 INT8 · Ref2VA 剪枝主模型",
        "category": "dit",
        "category_label": "可选 · 参考生视频/配音",
        "desc": "官方 Ref2VA 剪枝 INT8 满血版（约 19.5 GiB）；兼容 ControlNet / DWD 等需要剪枝底座的路径。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616, ms=True),
        ],
    },
    {
        "id": "h3_int8_fl2va",
        "name": "H3 INT8 · FL2VA 剪枝主模型",
        "category": "dit",
        "category_label": "可选 · 文生/首尾帧",
        "desc": "官方 FL2VA 剪枝 INT8 满血版（约 19.5 GiB）；兼容 LightX2V / Pika / pi-H3 等 LoRA 与 DWD。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", 20970379616, ms=True),
        ],
    },
    {
        "id": "h3_fasth3_omni_int8",
        "name": "FastH3 Omni 8步 PDD 全能底座（INT8）",
        "category": "dit",
        "category_label": "可选 · 全能蒸馏",
        "desc": "内置 32-bin PDD 音视频双头蒸馏底座（约 20.7 GiB，免挂加速 LoRA，euler / 8步 / CFG 1.0）。",
        "required": False,
        "files": [
            _tela_model("FastVideo/FastH3-Omni-Comfy", "diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors",
                        "diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors", 22213723064),
        ],
    },
    {
        "id": "h3_singularity_ref2va_int8",
        "name": "Singularity v1.3 换人增强底座（INT8）",
        "category": "dit",
        "category_label": "可选 · 换人增强",
        "desc": "Singularity v1.3 Ref2VA 剪枝 INT8 底座（约 19.5 GiB）；远景人脸与动态还原更强。",
        "required": False,
        "files": [
            _tela_model("WarmBloodAban/Minimax-h3_Singularity", "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors",
                        "diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", 20967647456),
        ],
    },
    {
        "id": "h3_image_int4",
        "name": "H3-Image 主模型（INT4 · 16MP 生图）",
        "category": "dit",
        "category_label": "可选 · 生图",
        "desc": "MiniMax-H3-Image 原生 8–16MP 生图 DiT 通用 INT4 版（约 11.0 GiB）；比 INT8 更省显存。",
        "required": False,
        "files": [
            _tela_model("sfumato-ai/MiniMax-H3-INT4", "dit/minimax-h3-image-int4.safetensors",
                        "diffusion_models/minimax-h3-image-int4.safetensors", 11778080728),
        ],
    },
    {
        "id": "viggle_remake_swap_int8",
        "name": "Viggle Remake · 换角色模型（INT8）",
        "category": "dit",
        "category_label": "可选 · Viggle Remake",
        "desc": "官方 Viggle Remake 6 步换人 INT8 底座（约 19.5 GiB）；需要更高精度的 Remake 时可选。",
        "required": False,
        "files": [
            _tela_model("Viggle/Viggle-Remake", "int8/viggle_remake_swap_pruned_int8_convrot.safetensors",
                        "diffusion_models/viggle_remake_swap_pruned_int8_convrot.safetensors", 20970379616),
        ],
    },
    {
        "id": "viggle_remake_edit_int8",
        "name": "Viggle Remake · 视频编辑模型（INT8）",
        "category": "dit",
        "category_label": "可选 · Viggle Remake",
        "desc": "官方 Viggle Remake 6 步视频编辑 INT8 底座（约 19.5 GiB），支持 --pins 锚定重绘。",
        "required": False,
        "files": [
            _tela_model("Viggle/Viggle-Remake", "int8/viggle_remake_edit_pruned_int8_convrot.safetensors",
                        "diffusion_models/viggle_remake_edit_pruned_int8_convrot.safetensors", 20970379616),
        ],
    },
    {
        "id": "lora_pika_ref2va_6step",
        "name": "Pika Flex 6 步极速换人/图生 LoRA",
        "category": "lora",
        "category_label": "可选 · 加速 LoRA",
        "desc": "将 Ref2VA 换人与图生视频压缩至 6 步极速出片（约 1.82 GiB）；配 Ref2VA 主模型，选后自动套用 Pika 6步参数。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "loras/pika_h3_flex_ref2va_v1_bf16.safetensors",
                        "loras/pika_h3_flex_ref2va_v1_bf16.safetensors", 1956172304, ms=True),
        ],
    },
    {
        "id": "lora_pika_fl2va_6step",
        "name": "Pika Flex 6 步文生视频加速 LoRA",
        "category": "lora",
        "category_label": "可选 · 加速 LoRA",
        "desc": "配合 FL2VA 主模型实现 6 步极速文生有声视频（约 1.82 GiB）；选后自动套用 Pika 6步参数。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/MiniMax-H3", "loras/pika_h3_flex_fl2va_v1_bf16.safetensors",
                        "loras/pika_h3_flex_fl2va_v1_bf16.safetensors", 1956172304, ms=True),
        ],
    },
    {
        "id": "lora_anyflow2_ref2va_4step",
        "name": "AnyFlow 2.0 4步连续轨 LoRA（Ref2VA · Apache-2.0）",
        "category": "lora",
        "category_label": "可选 · 加速 LoRA",
        "desc": "NVIDIA AnyFlow 2.0 4步 Ref2VA 蒸馏 LoRA（约 2.59 GiB）；euler + 4步 + shift 12/3，tela 0.5.6+。",
        "required": False,
        "files": [
            _tela_model("sfumato-ai/AnyFlow2-H3-safetensors", "anyflow2_h3_ref2va_33b_4step_bf16.safetensors",
                        "loras/anyflow2_h3_ref2va_33b_4step_bf16.safetensors", 2781163424),
        ],
    },
    {
        "id": "lora_anyflow2_t2va_4step",
        "name": "AnyFlow 2.0 4步连续轨 LoRA（T2VA · Apache-2.0）",
        "category": "lora",
        "category_label": "可选 · 加速 LoRA",
        "desc": "NVIDIA AnyFlow 2.0 4步 T2VA 蒸馏 LoRA（约 2.59 GiB）；euler + 4步 + shift 12/3，tela 0.5.6+。",
        "required": False,
        "files": [
            _tela_model("sfumato-ai/AnyFlow2-H3-safetensors", "anyflow2_h3_t2va_33b_4step_bf16.safetensors",
                        "loras/anyflow2_h3_t2va_33b_4step_bf16.safetensors", 2781163424),
        ],
    },
    {
        "id": "lora_codecopsd",
        "name": "CodecOPSD 换人参考 Token 裁剪加速器",
        "category": "lora",
        "category_label": "可选 · 参考加速",
        "desc": "自动剪除约 70% 冗余参考 Token（约 2.44 GiB）；仅「参考生视频」模式生效，自动以 :ref + --ref-tokens codec 加载。",
        "required": False,
        "files": [
            _tela_model("HikariDawn/CodecOPSD-H3-Ref2VA", "codecopsd_minimax_h3_ref2va.safetensors",
                        "loras/codecopsd_minimax_h3_ref2va.safetensors", 2620463888),
        ],
    },
    {
        "id": "dwd_adapter_pih3",
        "name": "pi-H3 1.5 4步 DWD 免解码适配器",
        "category": "dwd",
        "category_label": "可选 · pi-H3 4步 DWD",
        "desc": "配合 FL2VA 底座 + piflow 4步极速生成，直接绕过 Video VAE 解码器（约 2.04 GiB）；下载后在高级设置打开 DWD 开关。",
        "required": False,
        "files": [
            _tela_model("Lakonik/pi-H3", "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
                        "dwd_adapters/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors", 2192176240),
        ],
    },
    {
        "id": "lora_taomate_refvsr_adapter",
        "name": "TaoMate-RefVSR 2K Adapter LoRA（BF16）",
        "category": "lora",
        "category_label": "可选 · 2K 精修配套",
        "desc": "TaoMate-RefVSR 配套 Ref2VA 适配器（约 2.31 GiB）；搭配 TaoMate 潜空间放大器提升 2K 细节保真度。",
        "required": False,
        "files": [
            _tela_model("TaoLiveAIGC/TaoMate-RefVSR", "adapter.safetensors",
                        "loras/taomate_refvsr_adapter.safetensors", 2480974048),
        ],
    },
    {
        "id": "relayvsr_x2",
        "name": "RelayVSR ×2 极速超分（INT8 主模型 + Flash VAE）",
        "category": "upscaler",
        "category_label": "可选 · 像素超分",
        "desc": "原生 C++/CUDA 2倍超分套装（约 4.93 GiB）；低显存、速度快，用于成片像素超分。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/RelayVSR", "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
                        "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors", 5163295248),
            _tela_model("Comfy-Org/RelayVSR", "vae/relayvsr_flash_vae_x2_fp32.safetensors",
                        "vae/relayvsr_flash_vae_x2_fp32.safetensors", 127759464),
        ],
    },
    {
        "id": "relayvsr_x4",
        "name": "RelayVSR ×4 原生 4倍超分（INT8 主模型 + Flash VAE）",
        "category": "upscaler",
        "category_label": "可选 · 像素超分",
        "desc": "原生 C++/CUDA 4倍超分套装（约 4.93 GiB）；一步出 4× 清晰细节，tela 0.5.20+。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/RelayVSR", "diffusion_models/relayvsr_x4_int8_convrot.safetensors",
                        "diffusion_models/relayvsr_x4_int8_convrot.safetensors", 5164179952),
            _tela_model("Comfy-Org/RelayVSR", "vae/relayvsr_flash_vae_x4_fp32.safetensors",
                        "vae/relayvsr_flash_vae_x4_fp32.safetensors", 127759784),
        ],
    },
    {
        "id": "seedvr2_3b",
        "name": "SeedVR2 3B 质感超分（INT8 主模型 + EMA VAE）",
        "category": "upscaler",
        "category_label": "可选 · 像素超分",
        "desc": "SeedVR2 3B 2D/3D 质感超分套装（约 3.69 GiB）；人物皮肤质感与 3D 时序一致性强，含共用 EMA VAE。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
                        "diffusion_models/seedvr2_3b_int8_convrot.safetensors", 3458259704),
            _tela_model("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors",
                        "vae/seedvr2_ema_vae_fp16.safetensors", 501324814),
        ],
    },
    {
        "id": "seedvr2_7b_sharp",
        "name": "SeedVR2 7B Sharp 旗舰高清超分（FP16 主模型 + EMA VAE）",
        "category": "upscaler",
        "category_label": "可选 · 像素超分",
        "desc": "SeedVR2 7B Sharp 旗舰锐度套装（约 15.8 GiB）；默认自动即时量化为 INT8 运行，含共用 EMA VAE。",
        "required": False,
        "files": [
            _tela_model("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_sharp_fp16.safetensors",
                        "diffusion_models/seedvr2_7b_sharp_fp16.safetensors", 16480583960),
            _tela_model("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors",
                        "vae/seedvr2_ema_vae_fp16.safetensors", 501324814),
        ],
    },
    {
        "id": "latent_upscaler_3d_conv",
        "name": "H3 3D-Conv v1 潜空间二采放大器（BF16）",
        "category": "latent",
        "category_label": "可选 · 潜空间二采",
        "desc": "tela 0.5.20+ 原版 3D-Conv 潜空间二采放大器（约 659 MiB）；动态连贯、质感自然，与 LMS 二选一。",
        "required": False,
        "files": [
            _tela_model("LBH-123-AI/Minimax_h3_latent_Upscaler",
                        "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
                        "latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors", 690592992),
        ],
    },
    {
        "id": "latent_upscaler_lms_v01",
        "name": "H3 LMS v0.1 锐度潜空间二采放大器（FP16）",
        "category": "latent",
        "category_label": "可选 · 潜空间二采",
        "desc": "基于 3D-Conv 用 LMS 锐度集微调的社区增强版（约 659 MiB）；边缘更锐利，与 3D-Conv 二选一。",
        "required": False,
        "files": [
            _tela_model("Alissonerdx/Minimax-H3-ComfyUI", "latent_upscaler/h3_upscaler_lms_v0.1.safetensors",
                        "latent_upscale_models/h3_upscaler_lms_v0.1.safetensors", 690593048),
        ],
    },
    {
        "id": "latent_upscaler_taomate",
        "name": "TaoMate-RefVSR 2K 潜空间放大器（BF16）",
        "category": "latent",
        "category_label": "可选 · 潜空间二采",
        "desc": "tela 0.5.24+ 原生 TaoMate-RefVSR 潜空间放大器（约 1.29 GiB）；1~2 步生成清晰 2K 细节，建议搭配 TaoMate Adapter LoRA。",
        "required": False,
        "files": [
            _tela_model("TaoLiveAIGC/TaoMate-RefVSR", "upsampler.safetensors",
                        "latent_upscale_models/taomate_refvsr_upsampler.safetensors", 1382224896),
        ],
    },
    {
        "id": "depth_anything_v2",
        "name": "Depth-Anything-V2 Small（人脸 / 深度白模）",
        "category": "depth",
        "category_label": "可选 · 深度白模",
        "desc": "为 ControlNet 生成深度白模图（约 95 MiB，HF Transformers 格式）。",
        "required": False,
        "files": [
            _tela_model("depth-anything/Depth-Anything-V2-Small-hf", "config.json", "depth_anything_v2/config.json", 950, ms=True),
            _tela_model("depth-anything/Depth-Anything-V2-Small-hf", "preprocessor_config.json", "depth_anything_v2/preprocessor_config.json", 775, ms=True),
            _tela_model("depth-anything/Depth-Anything-V2-Small-hf", "model.safetensors", "depth_anything_v2/model.safetensors", 99173660, ms=True),
        ],
    },
]
TELA_MODEL_BY_ID = {x["id"]: x for x in TELA_MODEL_CATALOG}


def _tela_asset_installed(item):
    parts = []
    for f in item.get("files") or []:
        p = os.path.join(TELA_MODELS, f["rel"])
        exp = int(f.get("size") or 0)
        parts.append(os.path.isfile(p) and (not exp or fsize(p) == exp))
    if not parts:
        return False
    if all(parts):
        return True
    return False


def tela_assets_list(a=None):
    rows = []
    for it in TELA_MODEL_CATALOG:
        ok_count = 0
        for f in it.get("files") or []:
            p = os.path.join(TELA_MODELS, f["rel"])
            exp = int(f.get("size") or 0)
            if os.path.isfile(p) and (not exp or fsize(p) == exp):
                ok_count += 1
        total = len(it.get("files") or [])
        installed = ok_count == total and total > 0
        size = sum(int(f.get("size") or 0) for f in it.get("files") or [])
        first = (it.get("files") or [{}])[0].get("rel", "")
        rows.append({
            "id": it["id"], "name": it["name"], "category": it["category"],
            "category_label": it["category_label"], "desc": it["desc"],
            "required": bool(it.get("required")),
            "size": size, "installed": installed, "partial": ok_count if 0 < ok_count < total else 0,
            "files_total": total, "files_ok": ok_count,
            "path": os.path.join(TELA_MODELS, first),
        })
    return {"items": rows, "models_dir": TELA_MODELS}


def tela_assets_download(a):
    item_id = str(a.get("id") or "").strip()
    item = TELA_MODEL_BY_ID.get(item_id)
    if not item:
        raise RuntimeError("未知的 Tela 模型：" + item_id)
    if _tela_asset_installed(item):
        return {"ok": True, "message": f"已安装 {item['name']}，无需重复下载", "id": item_id}
    name = item["name"]
    files = item.get("files") or []
    total = sum(int(f.get("size") or 0) for f in files) or 1
    done = 0
    for f in files:
        dest = os.path.join(TELA_MODELS, f["rel"])
        ensure_parent(dest)
        exp = int(f.get("size") or 0)
        if os.path.isfile(dest) and (not exp or fsize(dest) == exp):
            done += exp
            continue
        fname = os.path.basename(f["rel"])
        def on_prog(frac, base=done, exp=exp, fname=fname):
            emit_progress(1 + (base + frac * exp) * 98.0 / total,
                          f"正在下载 {name} · {fname} {int(frac * 100)}%")
        emit_progress(1 + done * 98.0 / total, f"开始下载 {name} · {fname}")
        last_err = None
        for attempt in range(2):
            try:
                _download_file(f["urls"], dest, timeout=180, expected_size=exp, on_progress=on_prog)
                if exp and fsize(dest) != exp:
                    raise RuntimeError(f"大小校验失败：{f['rel']}（实际 {fsize(dest)} / 预期 {exp}）")
                last_err = None
                break
            except Exception as e:
                last_err = e
                try:
                    if os.path.exists(dest):
                        os.remove(dest)
                except OSError:
                    pass
                if attempt == 0:
                    time.sleep(1.0)
        if last_err is not None:
            raise last_err
        done += exp
    emit_progress(100, f"下载完成：{name}")
    return {"ok": True, "message": f"已安装 Tela 模型：{name}", "id": item_id}


def tela_deps_list(a=None):
    fm = os.path.isfile
    bin_ok = fm(TELA_BIN) and os.access(TELA_BIN, os.X_OK)
    version = ""
    if bin_ok:
        try:
            import subprocess
            r = subprocess.run([TELA_BIN, "--version"], capture_output=True, text=True, timeout=5)
            version = (r.stdout or r.stderr or "").strip().splitlines()[0] if (r.stdout or r.stderr) else ""
        except Exception:
            version = "0.5.25"
    ff = os.path.join(TELA_RUNTIME, "bin", "ffmpeg")
    fp = os.path.join(TELA_RUNTIME, "bin", "ffprobe")
    ff_ok = fm(ff) and os.access(ff, os.X_OK)
    fp_ok = fm(fp) and os.access(fp, os.X_OK)
    rows = [
        {
            "id": "tela", "name": "Tela 0.5.25 运行时（macOS · sm_75）",
            "desc": "SkyMS 本地 CUDA 移植版 Tela（含默认 presets）；约 66 MB，不打进 App。",
            "size": fsize(TELA_BIN) if bin_ok else 68756904,
            "installed": bin_ok, "required": True, "version": version,
            "path": TELA_BIN,
        },
        {
            "id": "ffmpeg", "name": "FFmpeg 6.1.1（macOS x86_64）",
            "desc": "Tela 媒体读写与视频编码依赖（libx264 / VideoToolbox）；约 75 MB。",
            "size": 78862176, "installed": ff_ok, "required": True, "path": ff,
        },
        {
            "id": "ffprobe", "name": "FFprobe 6.1.1（macOS x86_64）",
            "desc": "Tela 探测输入媒体时长与流信息依赖；约 75 MB。",
            "size": 78862176, "installed": fp_ok, "required": True, "path": fp,
        },
    ]
    return {"items": rows, "runtime_dir": TELA_RUNTIME, "ready": bin_ok and ff_ok and fp_ok}


def _tela_import_bundle(path):
    import gzip, tarfile
    if not path or not os.path.isfile(path):
        raise RuntimeError("找不到 Tela 运行时包")
    os.makedirs(TELA_RUNTIME, exist_ok=True)
    root = os.path.realpath(TELA_RUNTIME)
    if path.lower().endswith(".tar.gz") or path.lower().endswith(".tgz"):
        with tarfile.open(path, "r:gz") as tf:
            for m in tf.getmembers():
                target = os.path.realpath(os.path.join(TELA_RUNTIME, m.name))
                if not (target == root or target.startswith(root + os.sep)):
                    raise RuntimeError("运行时包包含非法路径")
            tf.extractall(TELA_RUNTIME)
    elif path.lower().endswith(".gz"):
        dest = os.path.join(TELA_RUNTIME, "bin", os.path.basename(path)[:-3])
        ensure_parent(dest)
        with gzip.open(path, "rb") as fi, open(dest, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    else:
        dest = TELA_BIN
        ensure_parent(dest)
        shutil.copy2(path, dest)
    for name in ("tela", "ffmpeg", "ffprobe"):
        p = os.path.join(TELA_RUNTIME, "bin", name)
        if os.path.isfile(p):
            os.chmod(p, 0o755)
    # 若压缩包内层有顶层目录，自动探测 bin/tela
    if not os.path.isfile(TELA_BIN):
        for cur, dirs, files in os.walk(TELA_RUNTIME):
            if "tela" in files and os.path.basename(cur) == "bin":
                shutil.copy2(os.path.join(cur, "tela"), TELA_BIN)
                os.chmod(TELA_BIN, 0o755)
                for sib in ("ffmpeg", "ffprobe"):
                    sp = os.path.join(cur, sib)
                    if os.path.isfile(sp):
                        dp = os.path.join(os.path.dirname(TELA_BIN), sib)
                        if os.path.abspath(sp) != os.path.abspath(dp):
                            shutil.copy2(sp, dp)
                            os.chmod(dp, 0o755)
                break
    if not os.path.isfile(TELA_BIN):
        raise RuntimeError("运行时包中未找到 bin/tela")


def tela_dep_download(a):
    dep_id = str(a.get("id") or "").strip()
    if dep_id in ("ffmpeg", "ffprobe"):
        dest = os.path.join(TELA_RUNTIME, "bin", dep_id)
        if os.path.isfile(dest) and os.access(dest, os.X_OK):
            return {"ok": True, "message": f"{dep_id} 已安装", "id": dep_id}
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp_gz = dest + ".download.gz"
        urls = _TELA_FFMPEG_URLS if dep_id == "ffmpeg" else _TELA_FFPROBE_URLS
        emit_progress(2, f"开始下载 {dep_id}…")
        try:
            _download_file(urls, tmp_gz, timeout=120, on_progress=lambda f: emit_progress(2 + f * 93, f"正在下载 {dep_id} · {int(f * 100)}%"))
            import gzip
            emit_progress(96, f"正在解压 {dep_id}…")
            with gzip.open(tmp_gz, "rb") as fi, open(dest + ".part", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            os.replace(dest + ".part", dest)
            os.chmod(dest, 0o755)
        finally:
            try:
                if os.path.exists(tmp_gz): os.remove(tmp_gz)
            except OSError:
                pass
        emit_progress(100, f"{dep_id} 下载完成")
        return {"ok": True, "message": f"已安装 {dep_id}", "id": dep_id}
    if dep_id == "tela":
        if os.path.isfile(TELA_BIN) and os.access(TELA_BIN, os.X_OK):
            return {"ok": True, "message": "Tela 运行时已安装", "id": dep_id}
        urls = []
        env_url = os.environ.get("TELA_RUNTIME_URL", "").strip()
        if env_url:
            urls.append(env_url)
        urls += [_TELA_RELEASE_BASE + _TELA_BUNDLE_NAME, _TELA_RELEASE_MIRROR + _TELA_BUNDLE_NAME]
        local_candidates = [
            os.path.join(WORKSPACE, "resources", "runtime", "tela", _TELA_BUNDLE_NAME),
            os.path.expanduser("~/Documents/Tela-Mac/dist/" + _TELA_BUNDLE_NAME),
        ]
        tmp_pkg = os.path.join(TELA_RUNTIME, _TELA_BUNDLE_NAME + ".part")
        os.makedirs(TELA_RUNTIME, exist_ok=True)
        last_err = None
        emit_progress(2, "开始下载 Tela macOS 运行时…")
        try:
            _download_file(urls, tmp_pkg, timeout=180,
                           on_progress=lambda f: emit_progress(2 + f * 88, f"正在下载 Tela 运行时 · {int(f * 100)}%"))
            emit_progress(92, "正在安装 Tela 运行时…")
            _tela_import_bundle(tmp_pkg)
            last_err = None
        except Exception as e:
            last_err = e
        finally:
            try:
                if os.path.exists(tmp_pkg): os.remove(tmp_pkg)
            except OSError:
                pass
        if last_err is not None:
            for cand in local_candidates:
                if os.path.isfile(cand):
                    emit_progress(95, "云端不可达，改用本机已构建运行时包…")
                    _tela_import_bundle(cand)
                    last_err = None
                    break
        if last_err is not None:
            raise RuntimeError("云端 Tela 运行时包尚不可用（发布页未上传 tela 资源或网络不可达）。可在环境页用“导入运行时包…”安装本地包。原始错误：" + str(last_err))
        emit_progress(100, "Tela 运行时安装完成")
        return {"ok": True, "message": "已安装 Tela macOS 运行时", "id": dep_id}
    raise RuntimeError("未知的 Tela 依赖：" + dep_id)


def tela_import_runtime(a):
    path = str(a.get("path") or "").strip()
    _tela_import_bundle(path)
    return {"ok": True, "message": "已导入 Tela 运行时包"}

def main():
    if len(sys.argv) < 2:
        print("usage: model_manager.py list|msst_import|msst_export|msst_delete|svc_import|svc_export|svc_delete|diff_export|diff_delete <json>", file=sys.stderr)
        sys.exit(2)
    cmd = sys.argv[1]
    raw = sys.argv[2] if len(sys.argv) > 2 else "{}"
    o = json.loads(raw) if raw.strip().startswith("{") else {}
    try:
        if cmd == "list":
            res = list_all()
        elif cmd == "msst_import":
            res = msst_import(o)
        elif cmd == "msst_export":
            res = msst_export(o)
        elif cmd == "msst_delete":
            res = msst_delete(o)
        elif cmd == "msst_remote_list":
            res = msst_remote_list(o)
        elif cmd == "msst_download":
            res = msst_download(o)
        elif cmd == "pymss_download":
            res = pymss_download(o)
        elif cmd == "pymss_delete":
            res = pymss_delete(o)
        elif cmd == "svc_hub_list":
            res = svc_hub_list(o)
        elif cmd == "svc_hub_download":
            res = svc_hub_download(o)
        elif cmd == "hub_search":
            res = hub_search(o)
        elif cmd == "hub_files":
            res = hub_files(o)
        elif cmd == "hub_download":
            res = hub_download(o)
        elif cmd == "svc_pretrain_list":
            res = svc_pretrain_list(o)
        elif cmd == "svc_pretrain_download":
            res = svc_pretrain_download(o)
        elif cmd == "svc_train_pretrain_list":
            res = svc_train_pretrain_list(o)
        elif cmd == "svc_train_pretrain_download":
            res = svc_train_pretrain_download(o)
        elif cmd == "svc_import":
            res = svc_import(o)
        elif cmd == "svc_export":
            res = svc_export(o)
        elif cmd == "svc_delete":
            res = svc_delete(o)
        elif cmd == "diff_export":
            res = diff_export(o)
        elif cmd == "diff_delete":
            res = diff_delete(o)
        elif cmd == "cluster_export":
            res = cluster_export(o)
        elif cmd == "cluster_delete":
            res = cluster_delete(o)
        elif cmd == "zip_import":
            res = zip_import(o)
        elif cmd == "lyric_download":
            res = lyric_download(o)
        elif cmd == "lyric_delete":
            res = lyric_delete(o)
        elif cmd == "lyric_export":
            res = lyric_export(o)
        elif cmd == "lyric_import":
            res = lyric_import(o)
        elif cmd == "rvc_assets_list":
            res = rvc_assets_list(o)
        elif cmd == "rvc_assets_download":
            res = rvc_assets_download(o)
        elif cmd == "rvc_train_pretrain_list":
            res = rvc_train_pretrain_list(o)
        elif cmd == "rvc_train_pretrain_download":
            res = rvc_train_pretrain_download(o)
        elif cmd == "rvc_train_info":
            res = rvc_train_info(o)
        elif cmd == "rvc_import":
            res = rvc_import(o)
        elif cmd == "rvc_delete":
            res = rvc_delete(o)
        elif cmd == "tela_assets_list":
            res = tela_assets_list(o)
        elif cmd == "tela_assets_download":
            res = tela_assets_download(o)
        elif cmd == "tela_deps_list":
            res = tela_deps_list(o)
        elif cmd == "tela_dep_download":
            res = tela_dep_download(o)
        elif cmd == "tela_import_runtime":
            res = tela_import_runtime(o)
        elif cmd == "mirror_config_get":
            res = mirror_config_get(o)
        elif cmd == "mirror_config_set":
            res = mirror_config_set(o)
        else:
            raise RuntimeError("未知命令: " + cmd)
        print("@@JSON@@" + json.dumps(res, ensure_ascii=False), flush=True)
    except Exception as e:
        print("@@JSON@@" + json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
