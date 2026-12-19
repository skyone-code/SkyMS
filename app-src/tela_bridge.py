#!/usr/bin/env python3
"""Tela (MiniMax-H3) bridge for Sky MS.

轻量桥接层：只负责参数组装、调用用户目录里的 Tela 运行时、解析进度/日志、
写入历史记录，以及用 Depth-Anything-V2 生成深度白模控制图。
Tela 可执行文件、ffmpeg、H3 权重均在 ~/SkyMS 下按需云端下载，不进 App。
"""
import datetime
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.expanduser(os.environ.get("SKYMS_WORKSPACE") or os.environ.get("MSST_SVC_WORKSPACE") or "~/SkyMS")
RUNTIME_ROOT = os.path.join(WORKSPACE, "resources", "runtime", "tela")
TELA_BIN = os.environ.get("TELA_BIN") or os.path.join(RUNTIME_ROOT, "bin", "tela")
PDF_BIN = os.path.join(RUNTIME_ROOT, "bin", "ffmpeg")
FPROBE_BIN = os.path.join(RUNTIME_ROOT, "bin", "ffprobe")
MODELS_ROOT = os.path.join(WORKSPACE, "resources", "models", "Tela")
OUTPUT_DIR = os.path.join(WORKSPACE, "output", "tela")
HISTORY_FILE = os.path.join(OUTPUT_DIR, "history.json")
DEPTH_DIR = os.path.join(MODELS_ROOT, "depth_anything_v2")
FPS = 24
CONFIG_DIR = os.path.join(WORKSPACE, "config")
TELA_SETTINGS_FILE = os.path.join(CONFIG_DIR, "tela_settings.json")

DEFAULT_TELA_SETTINGS = {
    "models_dir": "",
    "crf": 12,
    "notify": True,
    "vram_budget": "auto",
    "ram_budget": "auto",
    "gpu_limit": "off",
    "preload_codecs": "auto",
    "spark": "on",
    "spark_reuse": "auto",
    "spectral": "off",
    "step_cache": "off",
    "video_codec": "libx264",
    "video_preset": "",
    "preview_mode": "linear",
    "extra_args": "",
    "text_quant": "auto",
    "text_encoder": "",
    "vae_file": "",
    "vae_enc": "auto",
    "vae_dec": "auto",
    "depth_model": "",
    "cache_dir": "",
}

TELA_SETTINGS_ENUMS = {
    "gpu_limit": {"off"} | {str(x) for x in range(10, 100, 5)},
    "preload_codecs": {"auto", "on", "off"},
    "spark": {"on", "off"},
    "spark_reuse": {"auto", "on", "off"},
    "spectral": {"off", "on", "speed"},
    "step_cache": {"off", "liteca"},
    "video_codec": {"libx264", "h264_nvenc", "nvenc", "auto"},
    "video_preset": {"", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "fast", "medium", "slow"},
    "preview_mode": {"auto", "taeh3_12", "taeh3_24", "linear", "off"},
    "text_quant": {"auto", "int8", "w4a8", "nvfp4a8"},
    "vae_enc": {"auto", "int8", "fp16"},
    "vae_dec": {"auto", "int8", "int4"},
    "vram_budget": {"auto", "unlimited", "4gb", "6gb", "8gb", "12gb", "16gb", "24gb"},
    "ram_budget": {"auto", "8gb", "12gb", "16gb", "24gb"},
}


def load_tela_settings():
    data = {}
    try:
        with open(TELA_SETTINGS_FILE, encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            data = raw
    except Exception:
        data = {}
    out = dict(DEFAULT_TELA_SETTINGS)
    out.update({k: v for k, v in data.items() if k in DEFAULT_TELA_SETTINGS})
    try:
        out["crf"] = max(0, min(51, int(out.get("crf", 12))))
    except Exception:
        out["crf"] = 12
    out["notify"] = bool(out.get("notify", True))
    for k in ("models_dir", "extra_args", "text_encoder", "vae_file", "depth_model", "cache_dir", "video_preset"):
        out[k] = str(out.get(k) or "").strip()
    for k, allowed in TELA_SETTINGS_ENUMS.items():
        v = str(out.get(k) or "").strip().lower()
        if k == "gpu_limit":
            v = v.rstrip("%")
            if v in ("", "100", "auto"):
                v = "off"
        out[k] = v if v in allowed else DEFAULT_TELA_SETTINGS[k]
    return out


def save_tela_settings(data):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tmp = TELA_SETTINGS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, TELA_SETTINGS_FILE)


def current_models_root():
    cfg = load_tela_settings()
    d = str(cfg.get("models_dir") or "").strip()
    if d:
        return os.path.abspath(os.path.expanduser(d))
    return MODELS_ROOT


def current_cache_dir():
    cfg = load_tela_settings()
    d = str(cfg.get("cache_dir") or "").strip()
    if d:
        return os.path.abspath(os.path.expanduser(d))
    return os.path.join(RUNTIME_ROOT, "cache")


def _local_taeh3_available():
    """本机模型目录里是否已有 TAEH3 预览权重（不联网探测/下载）。"""
    root = current_models_root()
    for folder in ("vae_approx", "vae"):
        for name in ("taeh3_decoder_int8.safetensors", "taeh3.safetensors"):
            try:
                if os.path.isfile(os.path.join(root, folder, name)):
                    return True
            except OSError:
                pass
    return False


def preview_args(global_cfg, mode):
    """按设置组装 --preview 参数；默认 linear 零显存不联网，auto 只在本机有 TAEH3 时启用神经预览。"""
    pm = str(global_cfg.get("preview_mode") or "linear").strip().lower()
    if mode in ("img", "dub") or pm == "off":
        return ["--preview", "off"]
    scale = ["--preview-scale", "4"]
    if pm == "linear":
        return ["--preview", "linear"] + scale
    if not _local_taeh3_available():
        # 避免 auto 在无本地权重时联网下载导致国内卡顿
        return ["--preview", "linear"] + scale
    spec = "auto:fps=24" if pm == "taeh3_24" else "auto:fps=12"
    return ["--preview", spec] + scale


def _replace_symlink(src, dst):
    try:
        if os.path.islink(dst) or os.path.isfile(dst):
            os.unlink(dst)
        elif os.path.isdir(dst):
            shutil.rmtree(dst)
    except OSError:
        pass
    try:
        os.symlink(src, dst)
    except OSError:
        pass


def effective_model_view():
    """Tela 只认标准 VAE 文件名；用户手选了改名文件时，用只含软链接的视图目录映射成标准名。"""
    cfg = load_tela_settings()
    base = current_models_root()
    vf = str(cfg.get("vae_file") or "").strip()
    if not vf:
        return base
    src = vf if os.path.isabs(vf) else os.path.join(base, "vae", vf)
    if not os.path.isfile(src):
        return base
    bn = os.path.basename(src)
    std_names = ("minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_video_vae_fp16.safetensors")
    if bn in std_names:
        return base
    view = os.path.join(RUNTIME_ROOT, "model_view")
    os.makedirs(view, exist_ok=True)
    try:
        for n in os.listdir(view):
            p = os.path.join(view, n)
            if os.path.islink(p) or os.path.isfile(p):
                os.unlink(p)
            elif os.path.isdir(p):
                shutil.rmtree(p)
    except OSError:
        pass
    try:
        for n in os.listdir(base):
            if n == "vae":
                continue
            os.symlink(os.path.join(base, n), os.path.join(view, n))
        vdir = os.path.join(view, "vae")
        os.makedirs(vdir, exist_ok=True)
        bvae = os.path.join(base, "vae")
        if os.path.isdir(bvae):
            for n in os.listdir(bvae):
                os.symlink(os.path.join(bvae, n), os.path.join(vdir, n))
        std = "minimax_h3_video_vae_fp16.safetensors" if "fp16" in bn.lower() else "minimax_h3_video_vae_int8_convrot.safetensors"
        _replace_symlink(src, os.path.join(vdir, std))
        return view
    except OSError:
        return base


def _tela_running():
    try:
        r = subprocess.run(["pgrep", "-f", TELA_BIN], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _dir_stats(path):
    total = 0
    items = []
    if not os.path.isdir(path):
        return 0, items
    try:
        for e in sorted(os.scandir(path), key=lambda x: x.name):
            if e.is_dir(follow_symlinks=False):
                sz = 0
                for root, dirs, files in os.walk(e.path, followlinks=False):
                    for fn in files:
                        try:
                            sz += os.path.getsize(os.path.join(root, fn))
                        except OSError:
                            pass
                total += sz
                items.append({"name": e.name, "size": sz, "path": e.path, "dir": True})
            elif e.is_file(follow_symlinks=False):
                try:
                    sz = os.path.getsize(e.path)
                except OSError:
                    sz = 0
                total += sz
                items.append({"name": e.name, "size": sz, "path": e.path, "dir": False})
    except OSError:
        pass
    items.sort(key=lambda x: x.get("size", 0), reverse=True)
    return total, items


def _settings_info():
    cfg = load_tela_settings()
    base = current_models_root()
    te_dir = os.path.join(base, "text_encoders")
    vae_dir = os.path.join(base, "vae")
    text_encoders = []
    if os.path.isdir(te_dir):
        try:
            text_encoders = sorted(f for f in os.listdir(te_dir) if f.lower().endswith((".safetensors", ".gguf")))
        except OSError:
            pass
    vaes = []
    if os.path.isdir(vae_dir):
        try:
            vaes = sorted(f for f in os.listdir(vae_dir) if f.lower().endswith(".safetensors"))
        except OSError:
            pass
    version = ""
    if runtime_ready():
        try:
            r = subprocess.run([TELA_BIN, "--version"], capture_output=True, text=True, timeout=5, env=tela_env())
            version = (r.stdout or r.stderr or "").strip().splitlines()[0] if (r.stdout or r.stderr) else ""
        except Exception:
            version = ""
    return {
        "ok": True,
        "settings": cfg,
        "paths": {
            "models_dir": base,
            "default_models_dir": MODELS_ROOT,
            "cache_dir": current_cache_dir(),
            "default_cache_dir": os.path.join(RUNTIME_ROOT, "cache"),
            "output_dir": OUTPUT_DIR,
            "text_encoders_dir": te_dir,
            "vae_dir": vae_dir,
            "depth_dir": os.path.join(base, "depth_anything_v2"),
        },
        "text_encoders": text_encoders,
        "vaes": vaes,
        "engine": {"version": version},
    }


def cmd_settings_get(_a):
    return _settings_info()


def cmd_settings_set(a):
    body = a.get("settings") if isinstance(a.get("settings"), dict) else a
    cur = load_tela_settings()
    for k in DEFAULT_TELA_SETTINGS:
        if k in body and body[k] is not None:
            cur[k] = body[k]
    # 规范化并落盘
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(TELA_SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False, indent=2)
    norm = load_tela_settings()
    save_tela_settings(norm)
    if norm.get("cache_dir"):
        try:
            os.makedirs(current_cache_dir(), exist_ok=True)
        except OSError:
            pass
    return _settings_info()


def cmd_cache_info(_a):
    cdir = current_cache_dir()
    os.makedirs(cdir, exist_ok=True)
    total, items = _dir_stats(cdir)
    free = None
    try:
        free = shutil.disk_usage(cdir).free
    except OSError:
        pass
    return {"ok": True, "dir": cdir, "total": total, "free": free, "busy": _tela_running(), "items": items}


def cmd_cache_clear(a):
    if _tela_running():
        raise RuntimeError("Tela 正在运行，暂不能清理缓存；请等待生成结束或先停止任务。")
    cdir = current_cache_dir()
    if cdir in ("/", os.path.expanduser("~"), WORKSPACE, os.path.join(WORKSPACE, "resources")):
        raise RuntimeError("缓存目录配置不安全，拒绝清理：" + cdir)
    before, _ = _dir_stats(cdir)
    os.makedirs(cdir, exist_ok=True)
    keep = set(a.get("keep") or [])
    for n in os.listdir(cdir):
        if n in keep:
            continue
        p = os.path.join(cdir, n)
        try:
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
        except OSError:
            pass
    after, _ = _dir_stats(cdir)
    return {"ok": True, "freed": max(0, before - after), "total": after, "dir": cdir}

IMAGE_SIZE_MAP = {
    ("9:16", "1mp"): "736x1312", ("9:16", "2mp"): "1088x1920", ("9:16", "4mp"): "1536x2720",
    ("9:16", "6mp"): "1856x3296", ("9:16", "8mp"): "2144x3808", ("9:16", "12mp"): "2592x4608",
    ("9:16", "16mp"): "3072x5440",
    ("3:4", "1mp"): "864x1152", ("3:4", "2mp"): "1248x1664", ("3:4", "4mp"): "1728x2304",
    ("3:4", "6mp"): "2112x2816", ("3:4", "8mp"): "2432x3264", ("3:4", "12mp"): "3008x4000",
    ("3:4", "16mp"): "3456x4608",
    ("4:3", "1mp"): "1152x864", ("4:3", "2mp"): "1664x1248", ("4:3", "4mp"): "2304x1728",
    ("4:3", "6mp"): "2816x2112", ("4:3", "8mp"): "3264x2432", ("4:3", "12mp"): "4000x3008",
    ("4:3", "16mp"): "4608x3456",
    ("16:9", "1mp"): "1312x736", ("16:9", "2mp"): "1920x1088", ("16:9", "4mp"): "2560x1440",
    ("16:9", "6mp"): "3296x1856", ("16:9", "8mp"): "3840x2176", ("16:9", "12mp"): "4608x2592",
    ("16:9", "16mp"): "5120x2880",
    ("21:9", "1mp"): "1536x672", ("21:9", "2mp"): "2176x928", ("21:9", "4mp"): "3040x1312",
    ("21:9", "6mp"): "3744x1600", ("21:9", "8mp"): "4320x1856", ("21:9", "12mp"): "5280x2272",
    ("21:9", "16mp"): "6112x2624",
    ("1:1", "1mp"): "1024x1024", ("1:1", "2mp"): "1408x1408", ("1:1", "4mp"): "2048x2048",
    ("1:1", "6mp"): "2464x2464", ("1:1", "8mp"): "2816x2816", ("1:1", "12mp"): "3456x3456",
    ("1:1", "16mp"): "4096x4096",
}
IMAGE_ASPECT_RATIO = {"9:16": 9/16, "3:4": 3/4, "4:3": 4/3, "16:9": 16/9, "21:9": 21/9, "1:1": 1.0}
IMAGE_MP_PIXELS = {"1mp": 1_000_000, "2mp": 2_000_000, "4mp": 4_000_000, "6mp": 6_000_000,
                   "8mp": 8_000_000, "12mp": 12_000_000, "16mp": 16_000_000}


def _image_pixel_size(path):
    """读取图片宽高（PNG 头 / macOS sips），失败返回 None。"""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n":
            w = int.from_bytes(head[16:20], "big")
            h = int.from_bytes(head[20:24], "big")
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass
    try:
        r = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", path],
                           capture_output=True, text=True, timeout=6)
        w = h = 0
        for ln in (r.stdout or "").splitlines():
            if "pixelWidth:" in ln:
                w = int(ln.split(":")[-1].strip())
            elif "pixelHeight:" in ln:
                h = int(ln.split(":")[-1].strip())
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return None


def _resolve_image_size(aspect, megapixels, refs=None):
    """官方生图分辨率网格（1MP–16MP），支持 :source 跟随首张参考图。"""
    asp = str(aspect or "9:16").strip().lower()
    mp = str(megapixels or "4mp").strip().lower()
    if mp.isdigit():
        mp += "mp"
    src_dims = None
    if (asp in ("source", "auto", "original", "原图") or mp in ("source", "auto", "original", "原图")):
        if refs:
            for r in refs:
                if _is_image_path(r) and os.path.isfile(r):
                    src_dims = _image_pixel_size(r)
                    if src_dims:
                        break
        if asp in ("source", "auto", "original", "原图") and mp in ("source", "auto", "original", "原图"):
            if not src_dims:
                return None
            sw, sh = src_dims
            if sw * sh <= 16_820_000 and sw % 32 == 0 and sh % 32 == 0 and min(sw, sh) >= 256:
                return sw, sh
            scale = min(1.0, (16_820_000 / float(sw * sh)) ** 0.5)
            w = max(256, int((sw * scale) // 32) * 32)
            h = max(256, int((sw * scale) // 32) * 32)
            return w, h
        if asp in ("source", "auto", "original", "原图"):
            if not src_dims:
                asp = "9:16"
            else:
                ratio = src_dims[0] / float(src_dims[1])
                # 选最接近的官方比例档位，再按指定 MP 定尺寸
                best = min(IMAGE_ASPECT_RATIO, key=lambda k: abs(IMAGE_ASPECT_RATIO[k] - ratio))
                asp = best
        if mp in ("source", "auto", "original", "原图"):
            if not src_dims:
                mp = "4mp"
            else:
                if asp in IMAGE_ASPECT_RATIO:
                    # 保持比例并按源图像素面积落在最近档位
                    px = src_dims[0] * src_dims[1]
                    mp = min(IMAGE_MP_PIXELS, key=lambda k: abs(IMAGE_MP_PIXELS[k] - px))
                else:
                    mp = "4mp"
    key = (asp, mp)
    if key in IMAGE_SIZE_MAP:
        w, h = IMAGE_SIZE_MAP[key].split("x")
        return int(w), int(h)
    return None


MODE_LABELS = {
    "t2v": "文生视频",
    "i2v": "图生视频",
    "fl2v": "首尾帧",
    "ref": "参考生视频",
    "img": "生图",
    "extend": "续写",
    "dub": "配音",
    "upscale": "超分",
}


def emit(obj):
    print("@@JSON@@" + json.dumps(obj, ensure_ascii=False), flush=True)


def emit_progress(pct, label=""):
    try:
        print("@@PROGRESS@@%.1f|%s" % (max(0.0, min(100.0, float(pct))), label), flush=True)
    except Exception:
        pass


ANSI_CLEAN_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
HUD_UP_RE = re.compile(r"\x1b\[(\d+)A")
HUD_DOWN_RE = re.compile(r"\x1b\[(\d+)B")
HUD_HIDE = "\x1b[?25l"
HUD_SHOW = "\x1b[?25h"
HUD_EL = "\x1b[K"


class TelaHudParser:
    """解析 tela --preview=linear/auto 在 ANSI 模式下输出的半块字符 HUD。

    只处理 0.5.x 实际使用的协议：全帧重绘、单行补丁、隐藏/显示光标与普通日志；
    回调 on_hud(rows) 供前端渲染实时画面，on_log(text) 输出干净日志。
    """

    def __init__(self, on_hud, on_log, emit_interval=0.08):
        self.on_hud = on_hud
        self.on_log = on_log
        self.emit_interval = emit_interval
        self.in_hud = False
        self.rows = []
        self.cursor = 0
        self.buf = ""
        self.dirty = False
        self.last_emit = 0.0

    def _write_row(self, row, advance):
        if self.cursor < 0:
            self.cursor = 0
        while len(self.rows) < self.cursor:
            self.rows.append("")
        if self.cursor < len(self.rows):
            self.rows[self.cursor] = row
        else:
            self.rows.append(row)
        if advance:
            self.cursor += 1
        self.dirty = True

    def _maybe_emit(self, force=False):
        if not self.dirty or not self.rows:
            return
        now = time.monotonic()
        if force or (now - self.last_emit) >= self.emit_interval:
            self.on_hud(list(self.rows))
            self.last_emit = now
            self.dirty = False

    def _enter_hud(self):
        self.in_hud = True
        self.rows = []
        self.cursor = 0
        self.dirty = False

    def _finish_hud(self):
        self._maybe_emit(force=True)
        self.in_hud = False
        self.rows = []
        self.cursor = 0
        self.dirty = False

    @staticmethod
    def _split_show(seg):
        if HUD_SHOW in seg:
            before, after = seg.split(HUD_SHOW, 1)
            return before, after, True
        return seg, "", False

    @staticmethod
    def _strip_hide(seg):
        if HUD_HIDE in seg:
            return seg.replace(HUD_HIDE, ""), True
        return seg, False

    def _feed_newline(self):
        raw = self.buf
        self.buf = ""
        line, after_show, has_show = self._split_show(raw)
        line, has_hide = self._strip_hide(line)
        if has_hide:
            self._enter_hud()
        # 有的版本把 \x1b[NA\r 与行内容一起送出；兼容行首上移
        m_up = HUD_UP_RE.search(line)
        if m_up:
            if not self.in_hud:
                self._enter_hud()
            self.cursor = max(0, self.cursor - int(m_up.group(1)))
            line = HUD_UP_RE.sub("", line).lstrip("\r")
        if self.in_hud:
            row = line.replace(HUD_EL, "").rstrip("\r")
            if row or not has_show:
                self._write_row(row, advance=True)
            self._maybe_emit(force=has_show)
        else:
            clean = line.replace(HUD_EL, "").rstrip("\r")
            if clean.strip():
                self.on_log(clean)
        if has_show:
            self._finish_hud()
            clean_after = after_show.replace(HUD_EL, "").rstrip("\r")
            if clean_after.strip():
                self.on_log(clean_after)

    def _feed_cr(self):
        raw = self.buf
        self.buf = ""
        if not raw:
            return
        seg, after_show, has_show = self._split_show(raw)
        seg, has_hide = self._strip_hide(seg)
        if has_hide:
            self._enter_hud()
        if not self.in_hud:
            # 启动/校准状态行（\r...\x1b[K）不是日志，也不是预览帧
            if has_show:
                self._finish_hud()
            return
        m_up = HUD_UP_RE.search(seg)
        m_down = HUD_DOWN_RE.search(seg)
        if m_up and not m_down:
            self.cursor = max(0, self.cursor - int(m_up.group(1)))
            rest = HUD_UP_RE.sub("", seg).replace(HUD_EL, "")
            if rest.strip() and "▀" in rest:
                # 无换行的整行重绘：覆盖当前行但不前进（少见）
                self._write_row(rest, advance=False)
                self._maybe_emit(force=False)
            if has_show:
                self._finish_hud()
            return
        if m_down:
            if m_up:
                self.cursor = max(0, self.cursor - int(m_up.group(1)))
                seg = HUD_UP_RE.sub("", seg)
                m_down = HUD_DOWN_RE.search(seg)
            before = seg[:m_down.start()] if m_down else seg
            row = before.replace(HUD_EL, "")
            if row:
                self._write_row(row, advance=False)
            self.cursor = min(len(self.rows), self.cursor + int(m_down.group(1)))
            self._maybe_emit(force=True)
            if has_show:
                self._finish_hud()
            return
        rest = seg.replace(HUD_EL, "")
        if "▀" in rest:
            self._write_row(rest, advance=False)
            self._maybe_emit(force=False)
        if has_show:
            self._finish_hud()
            clean_after = after_show.replace(HUD_EL, "").rstrip("\r")
            if clean_after.strip():
                self.on_log(clean_after)

    def _feed_char(self, ch):
        if ch == "\n":
            self._feed_newline()
        elif ch == "\r":
            self._feed_cr()
        else:
            self.buf += ch

    def feed(self, text):
        for ch in text:
            self._feed_char(ch)

    def flush(self):
        if self.buf:
            if self.in_hud:
                row = self.buf.replace(HUD_EL, "").rstrip("\r")
                if row:
                    self._write_row(row, advance=True)
            else:
                clean = self.buf.replace(HUD_EL, "").rstrip("\r")
                if clean.strip():
                    self.on_log(clean)
            self.buf = ""
        self._maybe_emit(force=True)


def tela_env():
    env = os.environ.copy()
    cuda_lib = "/Library/SkyOneCode/cuda-sm75/lib"
    if os.path.isdir(cuda_lib):
        old = env.get("DYLD_LIBRARY_PATH", "")
        env["DYLD_LIBRARY_PATH"] = cuda_lib + (":" + old if old else "")
    nvjit = "/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
    if os.path.isfile(nvjit):
        env.setdefault("NVK_CUDA_NVJITLINK", nvjit)
    env["TELA_MODELS"] = effective_model_view()
    env["TELA_OUTPUT_DIR"] = OUTPUT_DIR
    cdir = current_cache_dir()
    try:
        os.makedirs(cdir, exist_ok=True)
    except OSError:
        pass
    env["TELA_CACHE"] = cdir
    env["TELA_SPILL_DIR"] = os.path.join(cdir, "spill")
    env["TELA_PREVIEW_PROTO"] = "ansi"
    env["TERM"] = "xterm-256color"
    env["NO_COLOR"] = ""
    env["COMFYUI_MODELS"] = "off"
    env["TELA_OFFLINE"] = env.get("TELA_OFFLINE", "0")
    if os.path.isfile(PDF_BIN):
        env["TELA_FFMPEG"] = PDF_BIN
    if os.path.isfile(FPROBE_BIN):
        env["TELA_FFPROBE"] = FPROBE_BIN
    bin_dir = os.path.join(RUNTIME_ROOT, "bin")
    if os.path.isdir(bin_dir):
        env["PATH"] = bin_dir + ":" + env.get("PATH", "")
    return env


def runtime_ready():
    return os.path.isfile(TELA_BIN) and os.access(TELA_BIN, os.X_OK)


def read_history():
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def write_history(items):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tmp = HISTORY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items[:500], f, ensure_ascii=False, indent=1)
    os.replace(tmp, HISTORY_FILE)


def cmd_status(_a):
    hist = read_history()
    models_root = current_models_root()
    models_hint = {}
    for name, sub in [
        ("fl2va", "diffusion_models/minimax-h3-fl2va-int4.safetensors"),
        ("ref2va", "diffusion_models/minimax-h3-ref2va-int4.safetensors"),
        ("text", "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors"),
        ("video_vae", "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
        ("audio_vae", "vae/minimax_h3_audio_vae_fp32.safetensors"),
        ("controlnet", "controlnet/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"),
        ("turbo_lora", "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
        ("depth", "depth_anything_v2/model.safetensors"),
        ("image", "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"),
        ("image_vae", "vae/ostris_h3_image_vae_fp16.safetensors"),
        ("image_vae_official", "vae/minimax_h3_image_vae_fp16.safetensors"),
        ("remake_swap_int4", "diffusion_models/viggle-remake-swap-int4.safetensors"),
        ("remake_swap_int8", "diffusion_models/viggle_remake_swap_pruned_int8_convrot.safetensors"),
    ]:
        models_hint[name] = os.path.isfile(os.path.join(models_root, sub))
    version = ""
    if runtime_ready():
        try:
            r = subprocess.run([TELA_BIN, "--version"], capture_output=True, text=True, timeout=5, env=tela_env())
            version = (r.stdout or r.stderr or "").strip().splitlines()[0] if (r.stdout or r.stderr) else ""
        except Exception:
            version = ""
    return {
        "ok": True,
        "runtime_installed": runtime_ready(),
        "runtime_version": version,
        "runtime_dir": RUNTIME_ROOT,
        "tela_bin": TELA_BIN,
        "ffmpeg_installed": os.path.isfile(PDF_BIN) and os.access(PDF_BIN, os.X_OK),
        "ffprobe_installed": os.path.isfile(FPROBE_BIN) and os.access(FPROBE_BIN, os.X_OK),
        "models_dir": current_models_root(),
        "settings_file": TELA_SETTINGS_FILE,
        "output_dir": OUTPUT_DIR,
        "models": models_hint,
        "history_count": len(hist),
        "core_ready": all(models_hint.get(k) for k in ("fl2va", "text", "video_vae", "audio_vae")),
    }


def cmd_doctor(_a):
    if not runtime_ready():
        raise RuntimeError("Tela 运行时尚未安装：请在「环境依赖」页下载或导入 Tela macOS 运行时。")
    try:
        r = subprocess.run([TELA_BIN, "doctor", "--json"], capture_output=True, text=True, timeout=40, env=tela_env())
        raw = r.stdout or ""
        if not raw.strip():
            raw = r.stderr or ""
        i = raw.find("{")
        j = raw.rfind("}")
        if i >= 0 and j > i:
            d = json.loads(raw[i:j + 1])
            gpu = d.get("gpu") or {}
            host = d.get("host") or {}
            media = d.get("media") or {}
            return {
                "ok": bool(d.get("ok")),
                "raw": d,
                "summary": {
                    "gpu": gpu.get("name", ""),
                    "support": gpu.get("support", ""),
                    "vram_total_mb": gpu.get("vram_total_mb", 0),
                    "vram_free_mb": gpu.get("vram_free_mb", 0),
                    "ram_total_mb": host.get("ram_total_mb", 0),
                    "ram_avail_mb": host.get("ram_avail_mb", 0),
                    "os": host.get("os", ""),
                    "ffmpeg": bool(media.get("ffmpeg")),
                    "ffprobe": bool(media.get("ffprobe")),
                    "version": d.get("version", ""),
                 },
            }
        raise RuntimeError((r.stderr or "tela doctor 未返回有效 JSON").strip()[:400])
    except subprocess.TimeoutExpired:
        raise RuntimeError("tela doctor 超时")


def cmd_history(_a):
    items = read_history()
    items.sort(key=lambda x: float(x.get("time") or 0), reverse=True)
    return {"ok": True, "items": items, "output_dir": OUTPUT_DIR}


def cmd_delete_history(a):
    hid = str(a.get("id") or "")
    items = read_history()
    keep, removed = [], None
    for it in items:
        if str(it.get("id")) == hid and removed is None:
            removed = it
        else:
            keep.append(it)
    if removed is None:
        raise RuntimeError("找不到历史记录")
    if a.get("delete_file"):
        p = removed.get("output") or ""
        if p and os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass
        side = removed.get("settings_file") or ""
        if side and os.path.isfile(side):
            try:
                os.remove(side)
            except OSError:
                pass
    write_history(keep)
    return {"ok": True, "message": "已删除历史记录", "id": hid}


def _has_any(paths, mode):
    for p in paths:
        if p and os.path.isfile(p):
            return True
    return False


def _first_model(folder, suffix):
    d = os.path.join(current_models_root(), folder)
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.endswith(suffix):
                return fn
    return ""


def _is_image_path(p):
    return str(p or "").lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"))


def _is_video_path(p):
    return str(p or "").lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"))


def _is_audio_path(p):
    return str(p or "").lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"))


def _resolve_model_rel(value, subdirs):
    """把界面传来的模型相对路径 / 绝对路径解析成绝对文件路径；找不到返回空串。"""
    v = str(value or "").strip()
    if not v:
        return ""
    if os.path.isabs(v):
        return v if os.path.isfile(v) else ""
    root = current_models_root()
    for sub in subdirs:
        cand = os.path.join(root, sub, v)
        if os.path.isfile(cand):
            return cand
    cand = os.path.join(root, v)
    return cand if os.path.isfile(cand) else ""


def _first_model_matching(folder, keywords=(), suffix=".safetensors"):
    d = os.path.join(current_models_root(), folder)
    if not os.path.isdir(d):
        return ""
    for fn in sorted(os.listdir(d)):
        low = fn.lower()
        if fn.endswith(suffix) and not fn.startswith(".") and all(k in low for k in keywords):
            return fn
    return ""


def _scan_subdir(subdirs, suffix=".safetensors", filter_fn=None):
    root = current_models_root()
    seen = set()
    out = []
    for sub in subdirs:
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for dirpath, _dirs, files in os.walk(base):
            for fn in sorted(files):
                if not fn.endswith(suffix):
                    continue
                full = os.path.join(dirpath, fn)
                if full in seen:
                    continue
                if filter_fn and not filter_fn(fn, full):
                    continue
                seen.add(full)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
                out.append({"name": os.path.splitext(fn)[0], "rel": rel, "path": full, "size": size})
    return out


def _ups_kind(n):
    n = n.lower()
    if "relayvsr" in n:
        role = "vae" if ("vae" in n or "flash" in n) else "dit"
        return ("relayvsr-x4" if "x4" in n else "relayvsr"), role
    if "seedvr2" in n or n.startswith("ema_vae") or ("seedvr" in n and "vae" in n):
        if "vae" in n:
            return "seedvr2-vae", "vae"
        if "7b" in n:
            return ("seedvr2-7b-sharp" if "sharp" in n else "seedvr2-7b"), "dit"
        return "seedvr2", "dit"
    return None, None


def _ups_files():
    root = current_models_root()
    dits, vaes = {}, {}
    for d in ("upscale_models", "diffusion_models"):
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dirpath, _dirs, files in os.walk(base):
            for fn in sorted(files):
                if not fn.endswith(".safetensors"):
                    continue
                k, role = _ups_kind(fn)
                if not k:
                    continue
                full = os.path.join(dirpath, fn)
                if role == "dit":
                    dits.setdefault(k, []).append(full)
                elif role == "vae":
                    vaes.setdefault(k, []).append(full)
    vae_base = os.path.join(root, "vae")
    if os.path.isdir(vae_base):
        for dirpath, _dirs, files in os.walk(vae_base):
            for fn in sorted(files):
                if not fn.endswith(".safetensors"):
                    continue
                k, role = _ups_kind(fn)
                if role == "vae":
                    vaes.setdefault(k, []).append(os.path.join(dirpath, fn))

    def pick(lst):
        if not lst:
            return ""
        return sorted(lst, key=lambda p: (0 if "fp16" in os.path.basename(p).lower() else 1 if "fp32" in os.path.basename(p).lower() else 2, p.lower()))[0]

    out = {}
    for key, vk in (("relayvsr", "relayvsr"), ("relayvsr-x4", "relayvsr"), ("seedvr2", "seedvr2-vae"),
                    ("seedvr2-7b", "seedvr2-vae"), ("seedvr2-7b-sharp", "seedvr2-vae")):
        out[key] = {"dit": pick(dits.get(key)), "vae": pick(vaes.get(vk))}
    return out


def _upscaler_spec(name):
    """界面选的超分模型 → --upscaler 参数值（含 VAE 完整路径）。"""
    name = str(name or "").strip()
    aliases = {"relayvsr": "relayvsr", "relayvsr-x2": "relayvsr", "relayvsr-x4": "relayvsr-x4",
               "seedvr2": "seedvr2", "seedvr2-7b": "seedvr2-7b", "seedvr2-7b-sharp": "seedvr2-7b-sharp"}
    files = _ups_files()
    if name in aliases:
        key = aliases[name]
        item = files.get(key) or {}
        if not item.get("dit"):
            raise RuntimeError("模型目录里没找到 %s 的超分主模型，请放到 diffusion_models 或 upscale_models" % name)
        if not item.get("vae"):
            raise RuntimeError("模型目录的 vae 里没找到 %s 需要的超分 VAE" % name)
        if key.startswith("relayvsr"):
            scale = "x4" if (key == "relayvsr-x4" or name == "relayvsr-x4") else "x2"
            return item["dit"] + ":" + scale + ":vae=" + item["vae"]
        return item["dit"] + ":vae=" + item["vae"]
    p = _resolve_model_rel(name, ("upscale_models", "diffusion_models", "latent_upscale_models"))
    if not p:
        raise RuntimeError("找不到超分模型：" + name)
    return p


PIKA_6STEP_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"


def _tela_dwd_present():
    root = current_models_root()
    base = os.path.join(root, "dwd_adapters")
    if os.path.isdir(base):
        for _dirpath, _dirs, files in os.walk(base):
            for fn in sorted(files):
                if fn.endswith(".safetensors") and "pi_h3" in fn.lower():
                    return os.path.join(base, fn)
    return ""


def _latent_upscaler_spec(spec):
    """latent 放大模型名/路径 + 模式参数 → --latent-upscaler 值。"""
    mode = str(spec.get("mode") or "split")
    name = str(spec.get("model") or "").strip()
    path = _resolve_model_rel(name, ("latent_upscale_models", "diffusion_models")) if name else ""
    if not path:
        raise RuntimeError("没有找到 H3 latent 放大模型（请放到 latent_upscale_models/，或选择已有文件）")
    scale = max(1.0, min(4.0, float(spec.get("scale") or 1.5)))
    out = path + (":x%g" % scale)
    if mode == "split":
        s1 = max(1, int(spec.get("s1") or 6))
        s2 = max(1, int(spec.get("s2") or 2))
        out += ":%d+%d" % (s1, s2)
    elif mode == "refine":
        d = max(0.05, min(1.0, float(spec.get("denoise") if spec.get("denoise") is not None else 0.55)))
        out += ":denoise=%g" % d
    return out


_SHOT_SEN = re.compile(r"^=+\s*FEIHOU_SHOT\s+(\d+)\s*=+\s*$", re.I)
_SHOT_DIR = re.compile(r"^@([A-Za-z_\u4e00-\u9fff]+)(?:(?:\s*[:：=＝]\s*|\s+)(.*?))?\s*$")


def _md_time(t):
    t = str(t or "").strip()
    if not t:
        return None
    try:
        parts = [float(x) for x in re.split(r"[:：]", t)]
    except Exception:
        return None
    if len(parts) > 3:
        return None
    v = 0.0
    for x in parts:
        v = v * 60.0 + x
    return v


def _normalize_shot_prompt(text):
    text = re.sub(r"@\s*(?:图片|图像|Picture|Image)\s*(\d+)", r"<Picture \1>", text, flags=re.I)
    text = re.sub(r"@\s*(?:视频|Video)\s*(\d+)", r"<Video \1>", text, flags=re.I)
    text = re.sub(r"@\s*(?:音频|音乐|Audio)\s*(\d+)", r"<Audio \1>", text, flags=re.I)
    text = re.sub(r"<\s*(?:图片|图像)\s*(\d+)\s*>", r"<Picture \1>", text)
    text = re.sub(r"<\s*视频\s*(\d+)\s*>", r"<Video \1>", text)
    text = re.sub(r"<\s*音频\s*(\d+)\s*>", r"<Audio \1>", text)
    return text.strip()


def _parse_storyboard_md(text):
    blocks_raw = []
    head = {}
    cur = None
    for ln in re.sub(r"^\ufeff", "", str(text or "")).splitlines():
        m = _SHOT_SEN.match(ln.strip())
        if m:
            cur = {"n": int(m.group(1)), "lines": []}
            blocks_raw.append(cur)
            continue
        if cur is not None:
            cur["lines"].append(ln)
        else:
            d = _SHOT_DIR.match(ln.strip())
            if d:
                head[d.group(1).lower()] = (d.group(2) or "").strip()
    blocks, errors = [], []
    off_vals = {"0", "false", "no", "off", "否", "不", "关", "none", "无", "不用"}
    for b in blocks_raw:
        directives = {}
        start = 0
        for i, ln in enumerate(b["lines"]):
            t = ln.strip()
            if not t:
                start = i + 1
                continue
            d = _SHOT_DIR.match(t)
            if not d:
                break
            directives[d.group(1).lower()] = (d.group(2) or "").strip()
            start = i + 1
        raw_prompt = "\n".join(b["lines"][start:]).strip()
        prompt = _normalize_shot_prompt(raw_prompt)
        if "range" not in directives:
            errors.append("分镜 %d 缺少 @range" % b["n"])
            continue
        toks = [x for x in re.split(r"\s*[-–—~～至]\s*", directives["range"].strip()) if x]
        tt = [_md_time(x) for x in toks]
        if len(toks) < 2 or tt[0] is None or tt[-1] is None or not (tt[-1] > tt[0]):
            errors.append("分镜 %d 的 @range 读不懂：%s" % (b["n"], directives["range"]))
            continue
        passthrough = "passthrough" in directives and directives["passthrough"].strip().lower() not in off_vals
        if not passthrough and not prompt:
            errors.append("分镜 %d 没有提示词" % b["n"])
            continue
        pics = None
        if "pictures" in directives:
            pv = directives["pictures"].strip().lower()
            if not pv or pv in off_vals:
                pics = []
            else:
                pics = []
                for tok in re.split(r"[\s,，;；、]+", pv):
                    try:
                        n = int(tok)
                        if n > 0:
                            pics.append(n)
                    except ValueError:
                        pass
        video = True
        if "video" in directives and directives["video"].strip().lower() in off_vals:
            video = False
        cont = "continue" in directives and directives["continue"].strip().lower() not in off_vals
        if passthrough:
            errors.append("分镜 %d 是 @passthrough 原片直出；SkyMS 当前分镜直出请直接用「续写」或剪辑，暂未自动拼接原片段" % b["n"])
            continue
        blocks.append({
            "n": b["n"], "start": tt[0], "end": tt[-1], "seconds": tt[-1] - tt[0],
            "prompt": prompt, "pics": pics, "video": video, "continue": cont,
        })
    return {"header": head, "blocks": blocks, "errors": errors,
            "total_seconds": sum(x["seconds"] for x in blocks)}


def cmd_storyboard_parse(a):
    path = str(a.get("path") or "").strip()
    if not path or not os.path.isfile(path):
        raise RuntimeError("找不到分镜 md 文件：" + path)
    try:
        text = open(path, encoding="utf-8-sig", errors="replace").read()
    except Exception as e:
        raise RuntimeError("读取分镜 md 失败：" + str(e))
    md = _parse_storyboard_md(text)
    if not md["blocks"] and md["errors"]:
        raise RuntimeError(md["errors"][0])
    if not md["blocks"]:
        raise RuntimeError("这个文件里没有找到分镜块（需要 ===== FEIHOU_SHOT 1 ===== 这样的分隔行）")
    return {"ok": True, "blocks": md["blocks"], "errors": md["errors"], "total_seconds": md["total_seconds"], "count": len(md["blocks"])}


def _validate_and_build(a):
    global_cfg = load_tela_settings()
    models_root = current_models_root()
    mode = str(a.get("mode") or "t2v")
    if mode not in MODE_LABELS or mode == "upscale":
        raise RuntimeError("未知的生成模式：" + mode)
    prompt = str(a.get("prompt") or "").strip()
    storyboard_path = str(a.get("storyboard_path") or "").strip()
    storyboard_md = None
    if storyboard_path:
        if not os.path.isfile(storyboard_path):
            raise RuntimeError("分镜 md 文件不存在：" + storyboard_path)
        try:
            storyboard_md = _parse_storyboard_md(open(storyboard_path, encoding="utf-8-sig", errors="replace").read())
        except Exception as e:
            raise RuntimeError("读取分镜 md 失败：" + str(e))
        if not storyboard_md["blocks"]:
            raise RuntimeError(storyboard_md["errors"][0] if storyboard_md["errors"] else "分镜 md 里没有可用的分镜块")
        if storyboard_md["errors"]:
            raise RuntimeError("分镜 md 有错误：" + "；".join(storyboard_md["errors"][:3]))
        if not prompt:
            prompt = "分镜 md · %d 块" % len(storyboard_md["blocks"])
    if not prompt:
        raise RuntimeError("请填写提示词")
    refs_in = [str(x) for x in (a.get("refs") or []) if str(x or "").strip()]
    swap_engine = str(a.get("swap_engine") or "").strip().lower()
    if swap_engine in ("remake", "viggle", "swap"):
        swap_engine = "viggle_swap"
    if swap_engine not in ("", "ref2va", "viggle_swap", "viggle_edit"):
        raise RuntimeError("未知的角色替换引擎：" + swap_engine)
    if mode != "ref":
        swap_engine = ""
    elif not swap_engine and bool(a.get("remake")):
        swap_engine = "viggle_swap"
    is_viggle = swap_engine in ("viggle_swap", "viggle_edit")
    remake = is_viggle
    if swap_engine and storyboard_md:
        raise RuntimeError("角色替换（Ref2VA / Viggle Swap / Viggle Edit）不支持分镜 md，请清空分镜文件或关闭角色替换")
    canvas_path = str(a.get("canvas_path") or a.get("canvas") or "").strip()
    mask_path = str(a.get("mask_path") or a.get("mask") or "").strip()
    mask_invert = bool(a.get("mask_invert"))
    mask_grow = max(0, min(256, int(a.get("mask_grow") or 0)))
    mask_feather = max(0, min(256, int(a.get("mask_feather") or 0)))
    denoise = float(a.get("denoise") if a.get("denoise") is not None else 1.0)
    denoise = max(0.05, min(1.0, denoise))
    facefix = bool(a.get("facefix"))
    refmods = a.get("refmods") if isinstance(a.get("refmods"), list) else []
    dials = a.get("dials") if isinstance(a.get("dials"), list) else []
    upscale_cfg = a.get("latent_upscaler") if isinstance(a.get("latent_upscaler"), dict) else {}
    if str(upscale_cfg.get("mode") or "off") in ("off", "", "none"):
        upscale_cfg = {}
    upscaler_name = str(a.get("upscaler_name") or a.get("upscaler") or "").strip()
    if upscaler_name.lower() in ("off", "none"):
        upscaler_name = ""

    if mode == "i2v" and not os.path.isfile(str(a.get("first_frame") or "")):
        raise RuntimeError("图生视频需要选择首帧图片")
    if mode == "fl2v":
        if not os.path.isfile(str(a.get("first_frame") or "")):
            raise RuntimeError("首尾帧模式需要选择首帧图片")
        if a.get("last_frame") and not os.path.isfile(str(a.get("last_frame") or "")):
            raise RuntimeError("尾帧图片不存在")
    if mode == "ref" and not refs_in and not refmods:
        raise RuntimeError("参考生视频至少需要一张参考图片或一段参考视频")
    if mode == "img":
        for r in refs_in:
            if not os.path.isfile(r):
                raise RuntimeError("参考图不存在：" + r)
            if not _is_image_path(r):
                raise RuntimeError("生图模式只支持图片参考：" + os.path.basename(r))
    if mode == "extend" and not os.path.isfile(str(a.get("extend_path") or "")):
        raise RuntimeError("续写需要选择前一段视频")
    if mode == "dub" and not os.path.isfile(str(a.get("dub_path") or "")):
        raise RuntimeError("配音需要选择输入视频")
    for r in refs_in:
        if mode != "img" and not os.path.isfile(r):
            raise RuntimeError("参考素材不存在：" + r)

    width = max(64, int(a.get("width") or 736))
    height = max(64, int(a.get("height") or 1024))
    duration = float(a.get("duration") or 5.0)
    if duration <= 0:
        duration = 5.0
    if duration > 600:
        duration = 600.0
    frames = int(a.get("frames") or max(1, round(duration * FPS)))
    if mode == "img":
        frames = 1
    elif mode != "dub":
        frames = max(1, min(14400, frames))
    if mode == "img":
        img_asp = str(a.get("image_aspect") or "").strip().lower()
        img_mp = str(a.get("image_megapixels") or "").strip().lower()
        if img_asp or img_mp:
            resolved = _resolve_image_size(img_asp or "9:16", img_mp or "4mp", refs_in)
            if resolved:
                width, height = resolved
    steps = int(a.get("steps") or 10)
    if upscale_cfg and str(upscale_cfg.get("mode") or "") == "split":
        steps = max(1, int(upscale_cfg.get("s1") or 6)) + max(1, int(upscale_cfg.get("s2") or 2))
    sampler = str(a.get("sampler") or "lcm")
    cfg = float(a.get("cfg") if a.get("cfg") is not None else 1.0)
    seed = int(a.get("seed") if a.get("seed") is not None else -1)
    # 全局设置页接管（Spectral / LiteCa / 编码 / CRF / 显存 / 精度）
    spectral = str(global_cfg.get("spectral") or "off")
    step_cache = str(global_cfg.get("step_cache") or "off")
    guidance = str(a.get("guidance") or "off")
    slg = str(a.get("slg") or "off")
    window_enabled = bool(a.get("window_enabled"))
    if mode == "img" or remake:
        window_enabled = False
    window_sec = float(a.get("window_seconds") or 0)
    window_frames = round(window_sec * FPS) if window_enabled and window_sec >= 3 else 0
    overlap_frames = round(float(a.get("window_overlap_seconds") or 0) * FPS)
    window_blend = str(a.get("window_blend") or "auto")
    window_rope = str(a.get("window_rope") or "local")
    use_control = bool(a.get("use_control"))
    control_path = str(a.get("control_path") or "")
    control_model = str(a.get("control_model") or "").strip() or _first_model_matching("controlnet")

    # 局部重绘 / FaceFix 校验
    if mask_path and not canvas_path:
        raise RuntimeError("填写遮罩时必须同时选择底图 / 底片（--canvas）")
    if facefix and (not canvas_path or not mask_path):
        raise RuntimeError("FaceFix 需要同时选择底片和遮罩")
    if denoise < 0.999 and not canvas_path:
        raise RuntimeError("重绘强度小于 1.0 时必须选择底片 / 底图")
    if canvas_path and not os.path.isfile(canvas_path):
        raise RuntimeError("底图 / 底片不存在：" + canvas_path)
    if mask_path and not os.path.isfile(mask_path):
        raise RuntimeError("遮罩文件不存在：" + mask_path)
    has_inpaint = bool(canvas_path)
    if canvas_path and mode in ("extend", "dub"):
        raise RuntimeError("续写 / 配音模式不支持局部重绘底图（--canvas），请清空底图 / 底片")
    if canvas_path and use_control:
        raise RuntimeError("ControlNet 不能和局部重绘 / 底图同时使用")
    if facefix and (remake or mode in ("i2v", "fl2v") or use_control):
        raise RuntimeError("FaceFix 不能和 Viggle Remake、首尾帧或 ControlNet 同时使用")

    # 角色替换校验：Ref2VA 经典换人 / Viggle Swap / Viggle Edit
    pins_csv = ""
    keyframe_until = 0.9
    if swap_engine == "ref2va":
        vids = [r for r in refs_in if _is_video_path(r)]
        imgs = [r for r in refs_in if _is_image_path(r)]
        auds = [r for r in refs_in if _is_audio_path(r)]
        if not vids:
            raise RuntimeError("Ref2VA 换人需要一段动作引导视频（<Video 1>）")
        if not imgs and not refmods:
            raise RuntimeError("Ref2VA 换人需要至少一张角色参考图或一个 RefMod")
        refs_in = imgs + vids + auds
        if frames < 5:
            raise RuntimeError("角色替换输出至少需要 5 帧（约 0.2 秒以上）")
    if remake:
        vids = [r for r in refs_in if _is_video_path(r)]
        if len(vids) != 1:
            raise RuntimeError("Viggle Remake 需要且只能放一段参考视频（动作 / 画面来源）")
        imgs = [r for r in refs_in if _is_image_path(r)]
        if not imgs and not refmods:
            raise RuntimeError("Viggle Remake 需要至少一张人物图或一个 RefMod")
        if frames < 5:
            raise RuntimeError("Viggle Remake 输出至少需要 5 帧（约 0.2 秒以上）")
        refs_in = vids + imgs + [r for r in refs_in if _is_audio_path(r)]
        if use_control:
            raise RuntimeError("Viggle Remake 不能和 ControlNet 同时使用")
        raw_pins = str(a.get("pins") or "").strip()
        if raw_pins:
            pins = []
            seen_pins = set()
            for tok in re.split(r"[\s,，;；]+", raw_pins):
                if not tok:
                    continue
                low = tok.lower()
                if low in ("none", "off", "-", "x", "跳过"):
                    val = "none"
                else:
                    if not tok.isdigit():
                        raise RuntimeError("关键帧锁定 (--pins) 只能填非负整数或 none，例如 12,190 或 none,0；无效项：" + tok)
                    val = int(tok)
                    if val in seen_pins:
                        raise RuntimeError("关键帧锁定 (--pins) 有重复帧号：%d" % val)
                    seen_pins.add(val)
                pins.append(val)
            if not any(isinstance(x, int) for x in pins):
                raise RuntimeError("关键帧锁定不能全部是 none，至少要有 1 个数字帧号锚定参考图")
            if len(pins) != len(imgs):
                raise RuntimeError("关键帧锁定有 %d 项，但当前原始参考图有 %d 张；每张参考图需对应 1 项帧号或 none（RefMod 不占名额）" % (len(pins), len(imgs)))
            remake_frames = ((max(5, frames) - 5) // 17) * 17 + 5
            nums = [x for x in pins if isinstance(x, int)]
            if nums and max(nums) >= remake_frames:
                raise RuntimeError("关键帧号 %d 超出当前片段对齐后总帧数（约 %d 帧，合法范围 0..%d）" % (max(nums), remake_frames, max(0, remake_frames - 1)))
            pins_csv = ",".join(str(x) for x in pins)
            try:
                keyframe_until = max(0.0, min(1.0, float(a.get("keyframe_until") if a.get("keyframe_until") is not None else 0.9)))
            except Exception:
                keyframe_until = 0.9
    if use_control:
        if not control_path or not os.path.isfile(control_path):
            raise RuntimeError("启用结构控制需要选择控制图 / 深度图")
        if not control_model:
            raise RuntimeError("缺少 H3 ControlNet-Union 2.0 模型，请在模型管理从云端下载")
        if not os.path.isfile(control_model):
            full = os.path.join(models_root, "controlnet", control_model)
            if os.path.isfile(full):
                control_model = full
            else:
                raise RuntimeError("找不到 ControlNet 模型：" + control_model)
        if window_frames > 0:
            raise RuntimeError("Tela 当前不支持 ControlNet + 窗口采样；请关闭窗口采样")
        if mode == "img":
            raise RuntimeError("ControlNet 不支持 H3-Image 生图模型，请关闭结构控制或改用视频模式")
    if window_frames > 0 and mode in ("extend", "dub"):
        raise RuntimeError("续写 / 配音模式不支持窗口采样，请关闭窗口采样")
    if upscale_cfg and str(upscale_cfg.get("mode") or "") == "split":
        if remake or has_inpaint or use_control or window_frames > 0:
            raise RuntimeError("latent 二采分段模式不能和 Remake、局部重绘、ControlNet 或长视频分窗口同时使用")
    if upscale_cfg and str(upscale_cfg.get("mode") or "") == "refine" and facefix and upscale_cfg:
        # refine 与 facefix 官方允许；不拦
        pass

    disabled_features = []
    if window_frames > 0:
        if guidance not in ("off", "", "linear"):
            disabled_features.append("引导方式 " + guidance)
            guidance = "off"
        if slg != "off":
            disabled_features.append("SLG")
            slg = "off"
    if spectral != "off":
        why = ""
        if mode == "img":
            why = "生图"
        elif mode in ("extend", "dub"):
            why = "续写/配音"
        elif remake:
            why = "Viggle Remake"
        elif window_frames > 0:
            why = "长视频分窗口"
        elif use_control:
            why = "ControlNet"
        elif has_inpaint:
            why = "局部重绘"
        elif sampler not in ("lcm", "euler", "piflow", "res_multistep", "dpmpp_2m"):
            why = "采样器 " + sampler
        elif guidance not in ("off", "", "linear") or slg != "off":
            why = "阶段引导/SLG"
        if why:
            disabled_features.append("Spectral（%s）" % why)
            spectral = "off"
    if step_cache != "off":
        why = ""
        if step_cache != "liteca":
            why = "仅支持 LiteCa"
        elif mode in ("extend", "dub", "img"):
            why = "续写/配音/生图"
        elif remake:
            why = "Viggle Remake"
        elif window_frames > 0:
            why = "长视频分窗口"
        elif use_control:
            why = "ControlNet"
        elif has_inpaint:
            why = "局部重绘"
        elif steps < 10:
            why = "步数不足 10"
        elif sampler not in ("euler", "piflow", "lcm", "res_multistep", "dpmpp_2m"):
            why = "采样器 " + sampler
        if why:
            disabled_features.append("LiteCa 步数缓存（%s）" % why)
            step_cache = "off"
    if slg != "off" and not re.match(r"^\d", slg):
        raise RuntimeError("SLG 格式示例：4:1.0:0..3:0.5（Block 范围:scale）")

    # checkpoint 选择
    ckpt_choice = str(a.get("checkpoint") or "auto")
    image_name = _first_model_matching("diffusion_models", ("image",)) or "minimax_h3_image_pruned_int8_convrot.safetensors"
    def _remake_model_for(engine):
        kind = "edit" if engine == "viggle_edit" else "swap"
        hit = _first_model_matching("diffusion_models", ("remake", kind))
        if hit:
            return hit
        # 嵌套目录也找一下（排序优先 int4 轻量版）
        cands = []
        for dirpath, _dirs, files in os.walk(os.path.join(models_root, "diffusion_models")):
            for fn in files:
                low = fn.lower()
                if fn.endswith(".safetensors") and "remake" in low and kind in low:
                    cands.append((0 if "int4" in low else 1, os.path.relpath(os.path.join(dirpath, fn), os.path.join(models_root, "diffusion_models"))))
        if cands:
            cands.sort()
            return cands[0][1]
        return "viggle-remake-%s-int4.safetensors" % kind
    remake_name = _remake_model_for(swap_engine)
    if ckpt_choice == "auto":
        if mode == "img":
            ckpt = image_name if os.path.isfile(os.path.join(models_root, "diffusion_models", image_name)) else "minimax-h3-ref2va-int4.safetensors"
        elif mode == "ref" and remake and os.path.isfile(os.path.join(models_root, "diffusion_models", remake_name)):
            ckpt = remake_name
        elif mode in ("ref", "dub"):
            ckpt = "minimax-h3-ref2va-int4.safetensors"
        else:
            ckpt = "minimax-h3-fl2va-int4.safetensors"
    elif ckpt_choice == "img":
        if not os.path.isfile(os.path.join(models_root, "diffusion_models", image_name)):
            raise RuntimeError("缺少 H3-Image 主模型，请在模型管理 → H3 视频模型 下载，或把 checkpoint 设为自动使用 Ref2VA")
        ckpt = image_name
    elif ckpt_choice == "remake":
        if not os.path.isfile(os.path.join(models_root, "diffusion_models", remake_name)):
            raise RuntimeError("缺少 Viggle Remake 主模型，请在模型管理下载，或主模型选用自动（普通 Ref2VA + Remake 模式）")
        ckpt = remake_name
    elif ckpt_choice in ("fl2va", "ref2va"):
        ckpt = "minimax-h3-%s-int4.safetensors" % ckpt_choice
    else:
        ckpt = os.path.basename(ckpt_choice)
    ckpt_path = os.path.join(models_root, "diffusion_models", ckpt)
    if not os.path.isfile(ckpt_path):
        raise RuntimeError("缺少主模型：%s，请在模型管理 → H3 视频模型 中从云端下载。" % ckpt)

    use_shots = bool(storyboard_md)
    shots_file = ""
    if use_shots:
        if mode in ("img", "extend", "dub"):
            raise RuntimeError("分镜 md 只支持视频生成模式（文生 / 图生 / 首尾帧 / 参考），不能用于生图、续写、配音")
        if remake:
            raise RuntimeError("分镜 md 暂不能和 Viggle Remake 同用")
        if canvas_path or facefix or use_control:
            raise RuntimeError("分镜 md 暂不能和局部重绘 / FaceFix / ControlNet 同用")
        if upscale_cfg and str(upscale_cfg.get("mode") or "") == "split":
            raise RuntimeError("分镜 md 暂不能和 latent 分段二采同用，请改用精修二采或关闭")
        image_refs = [r for r in refs_in if _is_image_path(r)]
        shots = []
        for blk in storyboard_md["blocks"]:
            shot = {"prompt": blk["prompt"], "seconds": max(0.2, round(float(blk["seconds"]), 3))}
            if blk.get("continue"):
                shot["chain"] = True
            if blk.get("pics") is not None:
                picked = []
                for idx in blk["pics"]:
                    if 1 <= idx <= len(image_refs):
                        picked.append(image_refs[idx - 1])
                    else:
                        raise RuntimeError("分镜 %d 需要图片 %d，但当前只有 %d 张参考图" % (blk["n"], idx, len(image_refs)))
                if picked:
                    shot["ref"] = picked
            shots.append(shot)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        job_tag = str(a.get("job_id") or uuid.uuid4().hex[:8])
        shots_file = os.path.join(OUTPUT_DIR, ".storyboard_%s.json" % job_tag)
        with open(shots_file, "w", encoding="utf-8") as f:
            json.dump(shots, f, ensure_ascii=False, indent=1)
        total_sec = sum(max(0.2, float(b["seconds"])) for b in storyboard_md["blocks"])
        duration = total_sec

    # refmods / dials 校验
    refmod_paths = []
    for rm in refmods:
        nm = str(rm.get("name") if isinstance(rm, dict) else rm or "").strip()
        if not nm:
            continue
        path = _resolve_model_rel(nm, ("refmods",)) if ("/" in nm or os.path.isabs(nm)) else os.path.join(models_root, "refmods", nm if nm.endswith(".safetensors") else nm + ".safetensors")
        if not os.path.isfile(path):
            raise RuntimeError("找不到 RefMod：「%s」。请确认 ~/SkyMS/resources/models/Tela/refmods 里有这个文件。" % nm)
        try:
            st = max(0.0, min(1.0, float(rm.get("strength", 1) if isinstance(rm, dict) else 1)))
            cp = max(1, min(10, int(rm.get("copies", 1) if isinstance(rm, dict) else 1)))
        except Exception:
            st, cp = 1.0, 1
        refmod_paths.append("%s:%g:%d" % (path, st, cp))
    dial_paths = []
    for d in dials:
        if not isinstance(d, dict):
            continue
        fv = str(d.get("file") or "").strip()
        if not fv:
            continue
        path = _resolve_model_rel(fv, ("dials", "loras/dials", "loras"))
        if not path:
            raise RuntimeError("找不到 Dial 文件：" + fv)
        try:
            st = max(-5.0, min(5.0, float(d.get("strength", 1))))
        except Exception:
            st = 1.0
        dial_paths.append("%s:%g%s" % (path, st, ":hold" if d.get("hold") else ""))

    args = [TELA_BIN, "render", "--checkpoint", ckpt_path]
    if mode == "img":
        args += ["--image-vae", "auto"]
    extra_loras_meta = []
    used_lora_paths = set()
    use_dwd = bool(a.get("use_dwd")) and mode in ("t2v", "i2v", "fl2v") and not remake
    if use_dwd:
        dwd_path = _tela_dwd_present()
        if not dwd_path:
            raise RuntimeError("已启用 pi-H3 DWD，但未安装适配器；请在模型管理 → H3 视频下载 pi-H3 DWD 适配器。")
        args += ["--dwd-adapter", dwd_path]
        sampler = "piflow"
        cfg = 1.0
        steps = 4
        extra_loras_meta.append({"file": os.path.basename(dwd_path), "strength": 1.0, "dwd": True})
    use_codecopsd = False
    use_pika_lora = False
    if a.get("use_turbo_lora") and mode != "img":
        lora = os.path.join(models_root, "loras", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors")
        if not os.path.isfile(lora):
            raise RuntimeError("已启用 Turbo 8 步加速，但缺少 LoRA 模型；请在模型管理下载，或关闭该选项。")
        args += ["--lora", lora + ":1.0:fold"]
        used_lora_paths.add(os.path.realpath(lora))
    for raw_l in (a.get("loras") if isinstance(a.get("loras"), list) else []):
        if not isinstance(raw_l, dict):
            continue
        lf = str(raw_l.get("file") or raw_l.get("name") or "").strip()
        if not lf:
            continue
        lpath = _resolve_model_rel(lf, ("loras",)) if ("/" in lf or os.path.isabs(lf)) else ""
        if not lpath:
            cand = os.path.join(models_root, "loras", lf if lf.endswith(".safetensors") else lf + ".safetensors")
            if os.path.isfile(cand):
                lpath = cand
        if not lpath or not os.path.isfile(lpath):
            raise RuntimeError("找不到附加 LoRA：" + lf)
        if os.path.realpath(lpath) in used_lora_paths:
            continue
        try:
            lst = max(0.0, min(2.0, float(raw_l.get("strength", 1.0) if raw_l.get("strength") is not None else 1.0)))
        except Exception:
            lst = 1.0
        base_low = os.path.basename(lpath).lower()
        if "codecopsd" in base_low:
            if mode != "ref" or remake:
                raise RuntimeError("CodecOPSD 仅适用于「参考生视频」（Ref2VA）模式，请切换模式或取消该 LoRA。")
            args += ["--lora", "%s:%g:ref" % (lpath, lst)]
            use_codecopsd = True
        elif "pika_h3_flex" in base_low and not use_dwd:
            use_pika_lora = True
            args += ["--lora", "%s:%g" % (lpath, lst)]
        else:
            args += ["--lora", "%s:%g" % (lpath, lst)]
        used_lora_paths.add(os.path.realpath(lpath))
        extra_loras_meta.append({"file": raw_l.get("file") or lf, "strength": lst})
    if use_codecopsd:
        args += ["--ref-tokens", "codec"]
    if use_shots:
        args += ["--shots", "@" + shots_file]
    else:
        args += ["--prompt", prompt]
    neg = str(a.get("negative_prompt") or "").strip()
    if neg:
        args += ["--prompt-neg", neg]
    args += ["--seed", str(seed)]
    args += ["--steps", str(steps), "--sampler", sampler, "--cfg", str(cfg)]
    shift = str(a.get("shift") or "").strip()
    if shift:
        args += ["--shift", shift]
    custom_knots = str(a.get("knots") or "").strip()
    if custom_knots:
        args += ["--knots", custom_knots]
    elif a.get("use_turbo_lora"):
        args += ["--knots", "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"]
    elif use_pika_lora and not remake and not use_dwd:
        args += ["--knots", PIKA_6STEP_KNOTS]
    elif remake and steps == 6:
        if swap_engine == "viggle_edit":
            args += ["--knots", "1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0"]
        else:
            args += ["--knots", "1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0"]
    if mode != "dub":
        args += ["--size", "%dx%d" % (width, height)]
        if not use_shots:
            args += ["--frames", str(frames)]
    if mode in ("i2v", "fl2v"):
        args += ["--first-frame", str(a.get("first_frame"))]
        if mode == "fl2v" and a.get("last_frame"):
            args += ["--last-frame", str(a.get("last_frame"))]
    if mode in ("ref", "img"):
        for r in refs_in:
            if r and os.path.isfile(r):
                args += ["--ref", r]
    if mode == "extend":
        ext = str(a.get("extend_path"))
        prefix = int(a.get("extend_frames") or 0)
        args += ["--extend", ext + ((":%d" % prefix) if prefix > 0 else "")]
    if mode == "dub":
        args += ["--dub", str(a.get("dub_path"))]
    if canvas_path:
        args += ["--canvas", canvas_path]
        if mask_path:
            mspec = mask_path
            if mask_invert:
                mspec += ":invert"
            if mask_grow:
                mspec += ":grow=%d" % mask_grow
            if mask_feather:
                mspec += ":feather=%d" % mask_feather
            args += ["--mask", mspec]
        if denoise < 0.999:
            args += ["--denoise", "%g" % denoise]
        if facefix:
            args += ["--facefix"]
    if remake:
        args += ["--remake", "on"]
        if pins_csv:
            args += ["--pins", pins_csv, "--keyframe-until", "%g" % keyframe_until]
    for rm_arg in refmod_paths:
        args += ["--refmod", rm_arg]
    for d_arg in dial_paths:
        args += ["--dial", d_arg]
    if upscaler_name:
        args += ["--upscaler", _upscaler_spec(upscaler_name)]
    if upscale_cfg:
        args += ["--latent-upscaler", _latent_upscaler_spec(upscale_cfg)]
    if use_control:
        strength = float(a.get("control_strength") if a.get("control_strength") is not None else 1.0)
        cstart = float(a.get("control_start") if a.get("control_start") is not None else 0.0)
        cend = float(a.get("control_end") if a.get("control_end") is not None else 0.75)
        args += ["--controlnet", "%s:%.2f:%.2f:%.2f" % (control_model, strength, cstart, cend), "--control", control_path]
    if spectral != "off":
        args += ["--spectral", spectral]
    if step_cache == "liteca":
        args += ["--step-cache", "liteca"]
    if guidance not in ("off", "") and mode not in ("img",):
        args += ["--guidance", guidance]
    if slg != "off" and mode not in ("img",):
        args += ["--slg", slg]
    if window_frames > 0:
        args += ["--window-frames", str(window_frames)]
        if overlap_frames > 0:
            args += ["--window-overlap", str(overlap_frames)]
        if window_blend and window_blend != "auto":
            args += ["--window-blend", window_blend]
        if window_rope and window_rope != "local":
            args += ["--window-rope", window_rope]
    audio = str(a.get("audio") or "auto")
    if mode != "img":
        if audio and audio != "auto":
            if audio == "forced" and has_inpaint and _is_video_path(canvas_path):
                args += ["--audio", canvas_path]
            else:
                args += ["--audio", {"off": "none"}.get(audio, audio)]
    # —— 全局设置参数透传 ——
    vram = str(global_cfg.get("vram_budget") or "auto").strip()
    if vram and vram not in ("auto", "unlimited"):
        args += ["--vram-budget", vram]
    ram = str(global_cfg.get("ram_budget") or "auto").strip()
    if ram and ram != "auto":
        args += ["--ram-budget", ram]
    gpu_limit = str(global_cfg.get("gpu_limit") or "off").strip()
    if gpu_limit and gpu_limit not in ("off", "auto"):
        args += ["--gpu-limit", gpu_limit]
    if global_cfg.get("preload_codecs") in ("on", "off"):
        args += ["--preload-codecs", global_cfg["preload_codecs"]]
    args += ["--spark", "off" if global_cfg.get("spark") == "off" else "on"]
    if global_cfg.get("spark_reuse") in ("on", "off"):
        args += ["--spark-reblock-reuse", global_cfg["spark_reuse"]]
    tq = str(global_cfg.get("text_quant") or "auto")
    if tq != "auto":
        args += ["--quant", "text=" + tq]
    te = str(global_cfg.get("text_encoder") or "").strip()
    if te:
        te_path = te if os.path.isabs(te) else os.path.join(models_root, "text_encoders", te)
        if os.path.isfile(te_path):
            args += ["--text-encoder", te_path]
    ve = str(global_cfg.get("vae_enc") or "auto")
    if ve in ("int8", "fp16") and mode != "img":
        args += ["--quant", "vae-video-enc=" + ve]
    vd = str(global_cfg.get("vae_dec") or "auto")
    if vd in ("int8", "int4") and mode != "img":
        args += ["--quant", "vae-video-dec=" + vd]
    codec = str(global_cfg.get("video_codec") or "libx264")
    codec = {"nvenc": "h264_nvenc"}.get(codec, codec)
    if codec not in ("libx264", "h264_nvenc", "auto"):
        codec = "libx264"
    if mode != "img":
        args += ["--video-codec", codec]
        crf = int(global_cfg.get("crf", 12) if global_cfg.get("crf") is not None else 12)
        args += ["--crf", str(max(0, min(51, crf)))]
        vpreset = str(global_cfg.get("video_preset") or "").strip().lower()
        if vpreset:
            args += ["--video-preset", vpreset]
        args += ["--pix-fmt", "yuv420p"]
    extra = str(global_cfg.get("extra_args") or "").strip()
    if extra:
        try:
            args += shlex.split(extra)
        except ValueError:
            pass
    args += preview_args(global_cfg, mode)
    args += ["--metadata", "sidecar"]
    meta = a.get("meta") if isinstance(a.get("meta"), dict) else {}
    meta = dict(meta)
    meta.update({
        "mode": mode, "mode_label": MODE_LABELS.get(mode, mode),
        "width": width, "height": height, "duration": (1.0 / FPS if mode == "img" else duration), "frames": frames,
        "fps": FPS, "steps": steps, "sampler": sampler, "cfg": cfg, "seed": seed,
        "spectral": spectral, "step_cache": step_cache, "guidance": guidance, "slg": slg,
        "window_enabled": window_enabled, "window_seconds": window_sec,
        "window_overlap_seconds": float(a.get("window_overlap_seconds") or 0),
        "window_blend": window_blend, "window_rope": window_rope,
        "use_control": use_control, "control_path": control_path,
        "control_strength": float(a.get("control_strength") if a.get("control_strength") is not None else 1.0),
        "control_start": float(a.get("control_start") if a.get("control_start") is not None else 0.0),
        "control_end": float(a.get("control_end") if a.get("control_end") is not None else 0.75),
        "use_turbo_lora": bool(a.get("use_turbo_lora")), "use_dwd": bool(a.get("use_dwd")),
        "use_codecopsd": bool(use_codecopsd), "knots": str(a.get("knots") or ""), "shift": str(a.get("shift") or ""),
        "audio": audio, "video_codec": codec, "crf": int(global_cfg.get("crf", 12) if global_cfg.get("crf") is not None else 12),
        "vram_budget": vram, "ram_budget": ram, "prompt": prompt,
        "negative_prompt": neg, "checkpoint": ckpt, "refs": refs_in,
        "remake": remake, "swap_engine": swap_engine, "pins": pins_csv, "keyframe_until": keyframe_until,
        "loras": extra_loras_meta, "image_aspect": str(a.get("image_aspect") or ""),
        "image_megapixels": str(a.get("image_megapixels") or ""),
        "canvas_path": canvas_path, "mask_path": mask_path,
        "mask_invert": mask_invert, "mask_grow": mask_grow, "mask_feather": mask_feather,
        "denoise": denoise, "facefix": facefix,
        "refmods": refmods if isinstance(refmods, list) else [],
        "dials": dials if isinstance(dials, list) else [],
        "upscaler_name": upscaler_name, "latent_upscaler": upscale_cfg,
        "image_vae": "auto" if mode == "img" else "",
        "gpu_limit": gpu_limit, "preload_codecs": global_cfg.get("preload_codecs"),
        "spark": global_cfg.get("spark"), "spark_reuse": global_cfg.get("spark_reuse"),
        "text_quant": tq, "text_encoder": te, "vae_enc": ve, "vae_dec": vd,
        "disabled_features": disabled_features,
        "storyboard_path": storyboard_path, "storyboard_shots": len(storyboard_md["blocks"]) if storyboard_md else 0,
        "storyboard_file": shots_file,
    })
    return mode, prompt, args, meta


def _slug(text):
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", text or "").strip("_")
    return s[:28] or "tela"


def cmd_run(a):
    if not runtime_ready():
        raise RuntimeError("Tela 运行时尚未安装：请在「环境依赖」页下载或导入 Tela macOS 运行时。")
    mode, prompt, args, meta = _validate_and_build(a)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    job_id = str(a.get("job_id") or uuid.uuid4().hex[:12])
    ts = datetime.datetime.now()
    name = str(a.get("name") or "").strip()
    base = name or ("%s_%s" % (mode, ts.strftime("%Y%m%d_%H%M%S")))
    base = _slug(base)
    out_ext = ".png" if mode == "img" else ".mp4"
    out_path = os.path.join(OUTPUT_DIR, base + out_ext)
    if os.path.exists(out_path):
        out_path = os.path.join(OUTPUT_DIR, "%s_%s%s" % (base, uuid.uuid4().hex[:4], out_ext))
    settings_path = os.path.splitext(out_path)[0] + ".sky.json"
    args += ["-o", out_path]

    log = open(os.path.join(OUTPUT_DIR, ".tela_%s.log" % job_id), "w", encoding="utf-8")
    log.write(" ".join(args) + "\n")
    log.flush()
    emit_progress(2, "正在启动 Tela 引擎…")
    child = None
    cancelled = {"v": False}

    def _sig(_signum, _frame):
        cancelled["v"] = True
        if child is not None and child.poll() is None:
            try:
                os.killpg(os.getpgid(child.pid), signal.SIGTERM)
            except Exception:
                try:
                    child.terminate()
                except Exception:
                    pass
            time.sleep(1.5)
            if child.poll() is None:
                try:
                    os.killpg(os.getpgid(child.pid), signal.SIGKILL)
                except Exception:
                    pass
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    step_re = re.compile(r"step[= ](\d+)\s*/\s*(\d+)")
    last_pct = 2.0
    last_hud_time = 0.0

    def handle_hud(rows):
        nonlocal last_pct, last_hud_time
        if not rows:
            return
        plain = "\n".join(ANSI_CLEAN_RE.sub("", r) for r in rows)
        m = re.search(r"step\s+(\d+)\s*/\s*(\d+)", plain)
        if m:
            cur, tot = int(m.group(1)), max(1, int(m.group(2)))
            pct = 8.0 + 82.0 * min(1.0, cur / tot)
            if pct > last_pct + 0.4 or cur >= tot:
                last_pct = pct
                emit_progress(pct, "采样中 %d / %d 步" % (cur, tot))
        elif "decode" in plain.lower() and last_pct < 90:
            last_pct = 90.0
            emit_progress(90, "正在解码 / 封装音视频…")
        print("@@HUD@@" + json.dumps({"rows": rows}, ensure_ascii=False), flush=True)
        last_hud_time = time.monotonic()

    def handle_log(text):
        nonlocal last_pct
        for raw in str(text).splitlines():
            line = raw.rstrip("\r")
            if not line:
                continue
            log.write(line + "\n")
            print(line, flush=True)
            m = step_re.search(line)
            if m:
                cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                pct = 8.0 + 82.0 * min(1.0, cur / tot)
                if pct > last_pct + 0.4 or cur >= tot:
                    last_pct = pct
                    emit_progress(pct, "采样中 %d / %d 步" % (cur, tot))
            elif "decode" in line.lower() or "encode" in line.lower() or "vae" in line.lower():
                if last_pct < 90:
                    last_pct = 90.0
                    emit_progress(90, "正在解码 / 封装音视频…")

    try:
        child = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
            env=tela_env(), start_new_session=True, cwd=ROOT,
        )
        import codecs
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        parser = TelaHudParser(handle_hud, handle_log)
        fd = child.stdout.fileno()
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            parser.feed(decoder.decode(chunk))
        tail = decoder.decode(b"", final=True)
        if tail:
            parser.feed(tail)
        parser.flush()
        rc = child.wait()
        log.close()
        if cancelled["v"]:
            raise RuntimeError("已取消生成")
        if rc != 0:
            tail = ""
            try:
                with open(os.path.join(OUTPUT_DIR, ".tela_%s.log" % job_id), encoding="utf-8", errors="replace") as f:
                    lines = [x.strip() for x in f.read().splitlines() if x.strip()]
                tail = "\n".join(lines[-4:])
            except Exception:
                pass
            raise RuntimeError("Tela 渲染失败（退出码 %d）%s" % (rc, ("：\n" + tail) if tail else ""))
        if not os.path.isfile(out_path) or os.path.getsize(out_path) < 1024:
            raise RuntimeError("Tela 未生成有效输出文件")
        meta.update({
            "id": job_id, "time": time.time(),
            "time_text": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "output": out_path, "output_name": os.path.basename(out_path),
            "size": os.path.getsize(out_path), "settings_file": settings_path,
        })
        with open(settings_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        hist = read_history()
        hist.insert(0, meta)
        write_history(hist)
        try:
            os.remove(os.path.join(OUTPUT_DIR, ".tela_%s.log" % job_id))
        except OSError:
            pass
        emit_progress(100, "生成完成")
        return {"ok": True, "id": job_id, "output": out_path, "name": os.path.basename(out_path), "message": "生成完成：" + os.path.basename(out_path), "entry": meta}
    finally:
        try:
            log.close()
        except Exception:
            pass
        if child is not None and child.poll() is None:
            try:
                os.killpg(os.getpgid(child.pid), signal.SIGTERM)
            except Exception:
                pass


def cmd_history_favorite(a):
    hid = str(a.get("id") or "")
    if not hid:
        raise RuntimeError("缺少历史记录 id")
    hist = read_history()
    found = False
    for item in hist:
        if str(item.get("id") or "") == hid:
            item["favorite"] = bool(a.get("favorite"))
            found = True
            break
    if not found:
        raise RuntimeError("找不到这条历史记录")
    write_history(hist)
    return {"ok": True, "id": hid, "favorite": bool(a.get("favorite"))}


def cmd_assets_info(_a):
    root = current_models_root()
    ckpts = []
    dm = os.path.join(root, "diffusion_models")
    if os.path.isdir(dm):
        for dirpath, _d, files in os.walk(dm):
            for fn in sorted(files):
                if not fn.endswith(".safetensors") or fn.startswith("."):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, dm).replace(os.sep, "/")
                low = fn.lower()
                if not any(k in low for k in ("h3", "minimax", "viggle")):
                    continue
                if "image" in low:
                    label = "H3-Image 生图"
                elif "viggle" in low or "remake" in low:
                    label = "Viggle Remake"
                elif "ref2va" in low:
                    label = "Ref2VA 参考生视频"
                elif "fl2va" in low:
                    label = "FL2VA 文生/首尾帧"
                else:
                    label = "H3 主模型"
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
                ckpts.append({"name": fn, "rel": rel, "path": full, "size": size, "label": label})
    refmods = _scan_subdir(("refmods",))
    dials = _scan_subdir(("dials", "loras/dials"))
    all_loras = _scan_subdir(("loras",))
    loras = [x for x in all_loras if "/dials/" not in ("/" + x.get("rel", "") + "/")]
    latents = _scan_subdir(("latent_upscale_models",), filter_fn=lambda fn, _f: any(k in fn.lower() for k in ("h3", "minimax", "taomate", "refvsr")))
    dwd_adapters = _scan_subdir(("dwd_adapters",))
    ufiles = _ups_files()
    ups_names = {
        "relayvsr-x2": "RelayVSR ×2", "relayvsr-x4": "RelayVSR ×4",
        "seedvr2": "SeedVR2", "seedvr2-7b": "SeedVR2 7B", "seedvr2-7b-sharp": "SeedVR2 7B Sharp",
    }
    upscalers = []
    for key, label in ups_names.items():
        if key == "relayvsr-x2":
            item = ufiles.get("relayvsr") or {}
        else:
            item = ufiles.get(key) or {}
        upscalers.append({"id": key, "name": label, "available": bool(item.get("dit") and item.get("vae"))})
    return {
        "ok": True,
        "models_root": root,
        "checkpoints": ckpts,
        "refmods": refmods,
        "dials": dials,
        "loras": loras,
        "dwd_adapters": dwd_adapters,
        "latent_upscalers": latents,
        "upscalers": upscalers,
        "has_image_model": any("image" in c["name"].lower() for c in ckpts),
        "has_remake_model": any(("viggle" in c["name"].lower() or "remake" in c["name"].lower()) for c in ckpts),
    }


def cmd_refmod_build(a):
    if not runtime_ready():
        raise RuntimeError("Tela 运行时尚未安装")
    name = str(a.get("name") or "").strip()
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,48}$", name):
        raise RuntimeError("RefMod 名称只能使用字母、数字、下划线和短横线（1–48 个字符）")
    refs = [str(x) for x in (a.get("refs") or []) if str(x or "").strip()]
    if not refs:
        raise RuntimeError("请至少选择一张图片或一段视频来构建 RefMod")
    for r in refs:
        if not os.path.isfile(r):
            raise RuntimeError("素材不存在：" + r)
    args = [TELA_BIN, "refmod"]
    for r in refs:
        args += ["--ref", r]
    args += ["-o", name]
    concept = str(a.get("concept") or "").strip()
    if concept:
        args += ["--concept", concept]
    desc = str(a.get("description") or "").strip()
    if desc:
        args += ["--description", desc]
    ret = str(a.get("retention") or "").strip()
    if ret:
        args += ["--retention", ret]
    max_sec = a.get("max_seconds")
    if max_sec:
        args += ["--max-seconds", str(float(max_sec))]
    frm = a.get("frames")
    if frm:
        args += ["--frames", str(int(frm))]
    emit_progress(5, "正在编码 RefMod…")
    r = subprocess.run(args, capture_output=True, text=True, env=tela_env(), cwd=ROOT)
    out_tail = "\n".join(((r.stdout or "") + "\n" + (r.stderr or "")).strip().splitlines()[-6:])
    if r.returncode != 0:
        raise RuntimeError("RefMod 构建失败（退出码 %d）%s" % (r.returncode, ("：\n" + out_tail) if out_tail else ""))
    path = os.path.join(current_models_root(), "refmods", name + ".safetensors")
    if not os.path.isfile(path):
        # 可能在 shadow model view 下，直接查文件
        alt = os.path.join(os.path.dirname(effective_model_view()), "refmods", name + ".safetensors")
        if os.path.isfile(alt):
            path = alt
    if not os.path.isfile(path):
        raise RuntimeError("RefMod 命令结束但没找到输出文件")
    emit_progress(100, "RefMod 构建完成")
    return {"ok": True, "name": name, "path": path, "message": "RefMod 已构建：" + name}


def cmd_upscale(a):
    if not runtime_ready():
        raise RuntimeError("Tela 运行时尚未安装")
    src = str(a.get("src") or "").strip()
    if not src or not os.path.isfile(src):
        raise RuntimeError("找不到要超分的视频或图片：" + src)
    name = str(a.get("upscaler") or "").strip()
    if not name:
        raise RuntimeError("请选择超分模型")
    spec = _upscaler_spec(name)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ext = ".png" if _is_image_path(src) else ".mp4"
    stem = _slug(os.path.splitext(os.path.basename(src))[0]) or "upscale"
    out_path = os.path.join(OUTPUT_DIR, "%s_upscaled_%s%s" % (stem, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), ext))
    args = [TELA_BIN, "render", "-i", src, "--upscaler", spec, "--preview", "off"]
    cfg = load_tela_settings()
    vram = str(cfg.get("vram_budget") or "auto")
    if vram not in ("auto", "unlimited", ""):
        args += ["--vram-budget", vram]
    gpu = str(cfg.get("gpu_limit") or "off")
    if gpu not in ("off", "auto", ""):
        args += ["--gpu-limit", gpu]
    if cfg.get("preload_codecs") in ("on", "off"):
        args += ["--preload-codecs", cfg["preload_codecs"]]
    args += ["--spark", "off" if cfg.get("spark") == "off" else "on"]
    if ext == ".mp4":
        codec = {"nvenc": "h264_nvenc"}.get(str(cfg.get("video_codec") or "libx264"), str(cfg.get("video_codec") or "libx264"))
        args += ["--video-codec", codec, "--crf", str(int(cfg.get("crf", 12) if cfg.get("crf") is not None else 12)), "--pix-fmt", "yuv420p"]
    extra = str(cfg.get("extra_args") or "").strip()
    if extra:
        try:
            args += shlex.split(extra)
        except ValueError:
            pass
    args += ["-o", out_path]
    job_id = str(a.get("job_id") or uuid.uuid4().hex[:12])
    ts = datetime.datetime.now()
    log_path = os.path.join(OUTPUT_DIR, ".tela_%s.log" % job_id)
    log = open(log_path, "w", encoding="utf-8")
    log.write(" ".join(args) + "\n")
    log.flush()
    emit_progress(3, "正在启动超分引擎…")
    child = None
    step_re = re.compile(r"step[= ](\d+)\s*/\s*(\d+)")
    last_pct = 3.0
    try:
        child = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                 env=tela_env(), start_new_session=True, cwd=ROOT)
        for line in child.stdout:
            line = line.rstrip("\n")
            log.write(line + "\n")
            if line:
                print(line, flush=True)
            m = step_re.search(line)
            if m:
                cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                pct = 8.0 + 84.0 * min(1.0, cur / tot)
                if pct > last_pct + 0.5 or cur >= tot:
                    last_pct = pct
                    emit_progress(pct, "超分中 %d / %d 步" % (cur, tot))
            elif "decode" in line.lower() or "encode" in line.lower():
                if last_pct < 92:
                    last_pct = 92.0
                    emit_progress(92, "正在编码输出…")
        rc = child.wait()
        log.close()
        if rc != 0:
            tail = ""
            try:
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    lines = [x.strip() for x in f.read().splitlines() if x.strip()]
                tail = "\n".join(lines[-4:])
            except Exception:
                pass
            raise RuntimeError("超分失败（退出码 %d）%s" % (rc, ("：\n" + tail) if tail else ""))
        if not os.path.isfile(out_path) or os.path.getsize(out_path) < 1024:
            raise RuntimeError("超分未生成有效输出文件")
        meta = {
            "id": job_id, "time": time.time(), "time_text": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "upscale", "mode_label": "超分", "prompt": "超分 · " + os.path.basename(src),
            "source": src, "upscaler_name": name, "output": out_path, "output_name": os.path.basename(out_path),
            "size": os.path.getsize(out_path), "settings_file": os.path.splitext(out_path)[0] + ".sky.json",
            "spark": cfg.get("spark"), "gpu_limit": gpu, "vram_budget": vram,
        }
        with open(meta["settings_file"], "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        hist = read_history()
        hist.insert(0, meta)
        write_history(hist)
        try:
            os.remove(log_path)
        except OSError:
            pass
        emit_progress(100, "超分完成")
        return {"ok": True, "id": job_id, "output": out_path, "name": os.path.basename(out_path), "message": "超分完成：" + os.path.basename(out_path), "entry": meta}
    finally:
        try:
            log.close()
        except Exception:
            pass
        if child is not None and child.poll() is None:
            try:
                os.killpg(os.getpgid(child.pid), signal.SIGTERM)
            except Exception:
                pass


def cmd_extract_last_frame(a):
    """把视频最后一帧抽成 PNG，用于「尾帧 → 图生视频首帧」。"""
    src = str(a.get("src") or a.get("path") or "").strip()
    if not src or not os.path.isfile(src):
        raise RuntimeError("找不到源视频：" + src)
    ffmpeg = PDF_BIN if (os.path.isfile(PDF_BIN) and os.access(PDF_BIN, os.X_OK)) else shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，请先在环境依赖页安装 Tela 运行时（含 ffmpeg）。")
    in_dir = os.path.join(WORKSPACE, "input")
    os.makedirs(in_dir, exist_ok=True)
    stem = _slug(os.path.splitext(os.path.basename(src))[0]) or "tela"
    out_path = os.path.join(in_dir, "%s_lastframe_%s.png" % (stem, datetime.datetime.now().strftime("%Y%m%d_%H%M%S")))
    last_err = ""
    for seek in ("-0.25", "-1.0"):
        try:
            r = subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-sseof", seek, "-i", src, "-frames:v", "1", "-update", "1", out_path],
                capture_output=True, text=True, timeout=30,
            )
            last_err = (r.stderr or r.stdout or "").strip()[-300:]
            if r.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 32:
                return {"ok": True, "output": out_path, "message": "已抽取尾帧：" + os.path.basename(out_path)}
        except Exception as e:
            last_err = str(e)
    raise RuntimeError("抽取尾帧失败" + (("：" + last_err) if last_err else ""))


# MARK: - 后台任务队列（独立进程运行，切换标签页 / 页面不会中断）

QUEUE_FILE = os.path.join(CONFIG_DIR, "tela_queue.json")
QUEUE_HUD_FILE = os.path.join(CONFIG_DIR, "tela_queue_hud.json")
QUEUE_LOCK_FILE = os.path.join(CONFIG_DIR, "tela_queue.lock")


def _pid_alive(pid):
    try:
        pid = int(pid or 0)
    except Exception:
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


class _QueueLock:
    def __enter__(self):
        os.makedirs(CONFIG_DIR, exist_ok=True)
        self.f = open(QUEUE_LOCK_FILE, "a+")
        fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *_exc):
        try:
            fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        finally:
            self.f.close()


def _queue_read_raw():
    try:
        with open(QUEUE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and isinstance(d.get("items"), list):
            return d
    except Exception:
        pass
    return {"items": [], "worker_pid": 0, "updated": 0}


def _queue_write_raw(d):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    d["updated"] = time.time()
    tmp = QUEUE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, QUEUE_FILE)


def _queue_update(fn):
    with _QueueLock():
        d = _queue_read_raw()
        out = fn(d)
        if out is not False:
            _queue_write_raw(d)
        return d


def _queue_clear_hud():
    try:
        if os.path.isfile(QUEUE_HUD_FILE):
            os.remove(QUEUE_HUD_FILE)
    except OSError:
        pass


def _queue_write_hud(rows):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = QUEUE_HUD_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "time": time.time()}, f, ensure_ascii=False)
        os.replace(tmp, QUEUE_HUD_FILE)
    except Exception:
        pass


def _queue_read_hud():
    try:
        with open(QUEUE_HUD_FILE, encoding="utf-8") as f:
            d = json.load(f)
        rows = d.get("rows") if isinstance(d, dict) else None
        return rows if isinstance(rows, list) else []
    except Exception:
        return []


def _queue_title(payload):
    mode = str(payload.get("mode") or "t2v")
    label = MODE_LABELS.get(mode, mode)
    name = str(payload.get("name") or "").strip()
    pr = " ".join(str(payload.get("prompt") or "").split())
    if pr:
        pr = pr[:26] + ("…" if len(pr) > 26 else "")
    return (name or label) + ((" · " + pr) if pr else "")


def _queue_sanitize_item(it):
    keep = ("id", "title", "status", "created", "started", "finished", "progress", "label",
            "output", "output_name", "error", "job_pid")
    out = {k: it.get(k) for k in keep if k in it}
    out["mode"] = (it.get("payload") or {}).get("mode") if isinstance(it.get("payload"), dict) else ""
    return out


def _queue_public():
    def fix(d):
        changed = False
        wp = d.get("worker_pid") or 0
        if wp and not _pid_alive(wp):
            d["worker_pid"] = 0
            changed = True
            for it in d.get("items", []):
                if it.get("status") == "running":
                    it["status"] = "failed"
                    it["error"] = "队列进程意外退出（可能被系统结束）"
                    it["label"] = "失败"
                    it["finished"] = time.time()
                    it["job_pid"] = 0
        return d if changed else False
    d = _queue_update(fix)
    items = [_queue_sanitize_item(x) for x in d.get("items", [])]
    live = bool(d.get("worker_pid") and _pid_alive(d.get("worker_pid")))
    running = next((x for x in items if x.get("status") == "running"), None)
    # 保留已完成/失败记录的最近 200 条
    return {"ok": True, "items": items, "worker_alive": live,
            "worker_pid": d.get("worker_pid") or 0,
            "running_id": running.get("id") if running else "",
            "hud_rows": _queue_read_hud() if running else [],
            "queued_count": sum(1 for x in items if x.get("status") == "queued")}


def _queue_spawn_worker():
    with _QueueLock():
        d = _queue_read_raw()
        wp = d.get("worker_pid") or 0
        if wp and _pid_alive(wp):
            return wp
        env = os.environ.copy()
        env["SKYMS_WORKSPACE"] = WORKSPACE
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "queue_worker"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True, close_fds=True, cwd=ROOT, env=env)
        d["worker_pid"] = p.pid
        _queue_write_raw(d)
        return p.pid


def cmd_queue_add(a):
    payload = a.get("payload") if isinstance(a.get("payload"), dict) else None
    if not payload:
        raise RuntimeError("队列任务缺少 payload")
    item = {
        "id": str(a.get("id") or payload.get("job_id") or uuid.uuid4().hex[:12]),
        "title": _queue_title(payload),
        "payload": payload,
        "status": "queued", "created": time.time(),
        "progress": 0, "label": "排队中", "output": "", "error": "",
    }
    def add(d):
        items = [x for x in d.get("items", []) if x.get("status") in ("queued", "running")]
        done = [x for x in d.get("items", []) if x.get("status") not in ("queued", "running")]
        d["items"] = [item] + items + done[:199]
    _queue_update(add)
    _queue_spawn_worker()
    return _queue_public()


def cmd_queue_start(_a):
    d = _queue_read_raw()
    if any(x.get("status") == "queued" for x in d.get("items", [])):
        _queue_spawn_worker()
    return _queue_public()


def cmd_queue_cancel(a):
    qid = str(a.get("id") or "")
    pid_to_kill = 0
    def cancel(d):
        nonlocal pid_to_kill
        for it in d.get("items", []):
            if qid and it.get("id") != qid:
                continue
            st = it.get("status")
            if st == "queued":
                it["status"] = "cancelled"; it["label"] = "已取消"; it["finished"] = time.time()
            elif st == "running":
                it["status"] = "cancelled"; it["label"] = "正在停止…"
                pid_to_kill = int(it.get("job_pid") or 0)
            if qid:
                break
    _queue_update(cancel)
    if pid_to_kill > 0:
        try:
            os.killpg(os.getpgid(pid_to_kill), signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid_to_kill, signal.SIGTERM)
            except Exception:
                pass
    return _queue_public()


def cmd_queue_remove(a):
    qid = str(a.get("id") or "")
    if not qid:
        raise RuntimeError("缺少队列任务 id")
    def rem(d):
        out = []
        for it in d.get("items", []):
            if it.get("id") == qid and it.get("status") not in ("running",):
                continue
            out.append(it)
        d["items"] = out
    _queue_update(rem)
    return _queue_public()


def cmd_queue_clear(a):
    mode = str(a.get("mode") or "finished").strip().lower()
    def clear(d):
        if mode in ("all", "pending"):
            for it in d.get("items", []):
                if it.get("status") == "queued":
                    it["status"] = "cancelled"; it["label"] = "已取消"; it["finished"] = time.time()
        if mode == "all":
            d["items"] = [it for it in d.get("items", []) if it.get("status") == "running"]
        else:
            d["items"] = [it for it in d.get("items", []) if it.get("status") in ("queued", "running")]
    _queue_update(clear)
    return _queue_public()


def cmd_queue_worker(_a):
    """后台串行队列进程：逐个调用 tela_bridge.py run，实时把进度/HUD 写入队列状态文件。"""
    me = os.getpid()
    idle_rounds = 0
    while True:
        with _QueueLock():
            d = _queue_read_raw()
            if d.get("worker_pid") not in (0, me):
                # 已有新的队列进程接管
                return {"ok": True, "worker": me, "exit": "superseded"}
            nxt = next((it for it in d.get("items", []) if it.get("status") == "queued"), None)
            if nxt is None:
                d["worker_pid"] = 0
                _queue_write_raw(d)
                return {"ok": True, "worker": me, "exit": "idle"}
            nxt["status"] = "running"
            nxt["started"] = time.time()
            nxt["progress"] = 1
            nxt["label"] = "正在启动 Tela 引擎…"
            nxt["job_pid"] = 0
            qid = nxt["id"]
            payload = nxt.get("payload") or {}
            d["worker_pid"] = me
            _queue_write_raw(d)
        _queue_clear_hud()
        env = os.environ.copy()
        env["SKYMS_WORKSPACE"] = WORKSPACE
        env["PYTHONUNBUFFERED"] = "1"
        child = None
        obj = None
        tail = []
        buf = b""
        rc = -1
        try:
            child = subprocess.Popen([sys.executable, os.path.abspath(__file__), "run", json.dumps(payload, ensure_ascii=False)],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     start_new_session=True, cwd=ROOT, env=env)
            with _QueueLock():
                d = _queue_read_raw()
                for it in d.get("items", []):
                    if it.get("id") == qid:
                        it["job_pid"] = child.pid
                _queue_write_raw(d)
            fd = child.stdout.fileno()
            last_hud = 0.0
            while True:
                chunk = os.read(fd, 8192)
                if not chunk:
                    break
                buf += chunk
                while True:
                    idxs = [i for i in (buf.find(b"\n"), buf.find(b"\r")) if i >= 0]
                    if not idxs:
                        break
                    i = min(idxs)
                    raw_line = buf[:i]
                    buf = buf[i + 1:]
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", "replace")
                    if line.startswith("@@PROGRESS@@"):
                        body = line[len("@@PROGRESS@@"):]
                        parts = body.split("|", 1)
                        try:
                            pct = float(parts[0].strip())
                        except Exception:
                            pct = None
                        label = parts[1] if len(parts) > 1 else ""
                        if pct is not None:
                            def upd(d, pct=pct, label=label):
                                for it in d.get("items", []):
                                    if it.get("id") == qid and it.get("status") == "running":
                                        it["progress"] = pct
                                        if label:
                                            it["label"] = label
                            _queue_update(upd)
                    elif line.startswith("@@HUD@@"):
                        now = time.monotonic()
                        if now - last_hud >= 0.045:
                            try:
                                h = json.loads(line[len("@@HUD@@"):])
                                rows = h.get("rows") if isinstance(h, dict) else None
                                if isinstance(rows, list) and rows:
                                    _queue_write_hud(rows)
                                    last_hud = now
                            except Exception:
                                pass
                    elif line.startswith("@@JSON@@"):
                        try:
                            o = json.loads(line[len("@@JSON@@"):])
                            if isinstance(o, dict):
                                obj = o
                        except Exception:
                            pass
                    elif line.strip():
                        tail.append(line)
                        if len(tail) > 40:
                            tail = tail[-40:]
            if buf.strip():
                line = buf.decode("utf-8", "replace")
                if line.startswith("@@JSON@@"):
                    try:
                        obj = json.loads(line[len("@@JSON@@"):])
                    except Exception:
                        pass
                elif not line.startswith("@@"):
                    tail.append(line); tail = tail[-40:]
            rc = child.wait()
        except Exception as exc:
            tail.append("队列启动失败：" + str(exc))
            rc = -1
        _queue_clear_hud()
        err_msg = ""
        if rc != 0 or not (isinstance(obj, dict) and obj.get("ok")):
            if isinstance(obj, dict) and obj.get("error"):
                err_msg = str(obj.get("error"))
            else:
                lines = [x.strip() for x in tail if x.strip() and not x.strip().startswith("nv")]
                err_msg = "队列任务失败（退出码 %s）%s" % (rc, ("：" + lines[-1]) if lines else "")
        def fin(d):
            for it in d.get("items", []):
                if it.get("id") != qid:
                    continue
                it["job_pid"] = 0
                it["finished"] = time.time()
                if it.get("status") == "cancelled":
                    it["label"] = "已取消"
                    it["progress"] = it.get("progress") or 0
                elif rc == 0 and isinstance(obj, dict) and obj.get("ok"):
                    it["status"] = "done"
                    it["progress"] = 100
                    it["label"] = "已完成"
                    it["output"] = obj.get("output") or ""
                    it["output_name"] = obj.get("name") or os.path.basename(it.get("output") or "")
                    it["error"] = ""
                else:
                    it["status"] = "failed"
                    it["label"] = "失败"
                    it["error"] = err_msg or "渲染失败"
                break
        _queue_update(fin)
        idle_rounds = 0


def cmd_depth(a):
    src = str(a.get("input") or "").strip()
    dst = str(a.get("output") or "").strip()
    if not src or not os.path.isfile(src):
        raise RuntimeError("请选择输入图片")
    if not dst:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        dst = os.path.join(OUTPUT_DIR, "depth_%s.png" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    cfg = load_tela_settings()
    model_dir = str(cfg.get("depth_model") or "").strip()
    model_dir = os.path.abspath(os.path.expanduser(model_dir)) if model_dir else os.path.join(current_models_root(), "depth_anything_v2")
    if os.path.isfile(model_dir):
        raise RuntimeError("深度模型设置需要填写文件夹（含 config.json / model.safetensors），不是单个文件：" + model_dir)
    if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        raise RuntimeError("缺少 Depth-Anything-V2 模型，请在模型管理 → H3 视频模型 中从云端下载。")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    try:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation
    except Exception as e:
        raise RuntimeError("加载深度模型依赖失败（需要 PyTorch + transformers + Pillow）：" + str(e))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
        model = DepthAnythingForDepthEstimation.from_pretrained(model_dir, local_files_only=True)
    except Exception as e:
        raise RuntimeError("加载 Depth-Anything-V2 失败：" + str(e))
    model.to(device).eval()
    image = Image.open(src).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        pred = model(**inputs).predicted_depth.unsqueeze(1)
    pred = torch.nn.functional.interpolate(pred, size=image.size[::-1], mode="bicubic", align_corners=False)
    prv = pred.squeeze().cpu()
    mn, mx = float(prv.min()), float(prv.max())
    gray = (prv - mn) / max(1e-6, mx - mn)
    arr = (gray.clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
    Image.fromarray(arr, mode="L").save(dst)
    return {"ok": True, "output": dst, "device": device, "message": "已生成深度白模：" + os.path.basename(dst)}


def main():
    if len(sys.argv) < 2:
        print("usage: tela_bridge.py status|doctor|history|delete_history|run|depth <json>", file=sys.stderr)
        sys.exit(2)
    cmd = sys.argv[1]
    raw = sys.argv[2] if len(sys.argv) > 2 else "{}"
    try:
        o = json.loads(raw) if raw.strip().startswith("{") else {}
    except Exception:
        o = {}
    try:
        if cmd == "status":
            res = cmd_status(o)
        elif cmd == "doctor":
            res = cmd_doctor(o)
        elif cmd == "history":
            res = cmd_history(o)
        elif cmd == "delete_history":
            res = cmd_delete_history(o)
        elif cmd == "run":
            res = cmd_run(o)
        elif cmd == "depth":
            res = cmd_depth(o)
        elif cmd == "settings_get":
            res = cmd_settings_get(o)
        elif cmd == "settings_set":
            res = cmd_settings_set(o)
        elif cmd == "cache_info":
            res = cmd_cache_info(o)
        elif cmd == "cache_clear":
            res = cmd_cache_clear(o)
        elif cmd == "assets_info":
            res = cmd_assets_info(o)
        elif cmd == "refmod_build":
            res = cmd_refmod_build(o)
        elif cmd == "upscale":
            res = cmd_upscale(o)
        elif cmd == "storyboard_parse":
            res = cmd_storyboard_parse(o)
        elif cmd == "history_favorite":
            res = cmd_history_favorite(o)
        elif cmd == "extract_last_frame":
            res = cmd_extract_last_frame(o)
        elif cmd == "queue_add":
            res = cmd_queue_add(o)
        elif cmd == "queue_start":
            res = cmd_queue_start(o)
        elif cmd == "queue_list":
            res = _queue_public()
        elif cmd == "queue_cancel":
            res = cmd_queue_cancel(o)
        elif cmd == "queue_remove":
            res = cmd_queue_remove(o)
        elif cmd == "queue_clear":
            res = cmd_queue_clear(o)
        elif cmd == "queue_worker":
            cmd_queue_worker(o)
            return
        else:
            raise RuntimeError("未知命令: " + cmd)
        emit(res)
    except SystemExit:
        return
    except Exception as e:
        emit({"ok": False, "error": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    main()
