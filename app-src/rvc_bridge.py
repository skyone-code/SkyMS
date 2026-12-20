#!/usr/bin/env python3
"""Sky MS · RVC 功能桥（离线转换 + 实时变声 worker + 模型/设备清单）

模式：
  rvc_bridge.py list
  rvc_bridge.py devices
  rvc_bridge.py assets
  rvc_bridge.py infer <json>      离线音频转换
  rvc_bridge.py selftest <json>   无设备的实时管线逐块自测（验证延迟/输出）
  rvc_bridge.py realtime          JSON-lines 常驻 worker（Swift 侧驱动）

实时管线对齐官方 RVC 2.3.260718 realtime_gui.py（SOLA、额外上下文、crossfade、rms 包络混合、
阈值门限），显式使用 fp32 + CUDA Graph，音频 I/O 走 CoreAudio（sounddevice/PortAudio）。
"""
import sys
import os
import json
import time
import math
import traceback
import threading
import importlib.util
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
WORKSPACE = os.path.expanduser(
    os.environ.get("SKYMS_WORKSPACE") or os.environ.get("MSST_SVC_WORKSPACE") or "~/SkyMS"
)
RVC_DIR = os.path.join(ROOT, "engines", "rvc")
RVC_ROOT = os.path.join(WORKSPACE, "resources", "models", "RVC")
RVC_WEIGHTS = os.path.join(RVC_ROOT, "weights")
RVC_INDICES = os.path.join(RVC_ROOT, "indices")
RVC_PRETRAIN = os.path.join(RVC_ROOT, "pretrain")
RVC_OUTPUT = os.path.join(WORKSPACE, "output", "conversion", "rvc")
RVC_TRAIN_ROOT = os.path.join(WORKSPACE, "output", "conversion", "training", "rvc")
RVC_TRAIN_DATASET = os.path.join(WORKSPACE, "input", "conversion", "dataset_raw_rvc")
RVC_PRETRAIN_ROOT = RVC_PRETRAIN
HUBERT_DIR = os.path.join(RVC_PRETRAIN, "hubert_base")
RMVPE_DIR = os.path.join(RVC_PRETRAIN, "rmvpe")
RMVPE_FILE = os.path.join(RVC_PRETRAIN, "rmvpe.pt")

os.environ.setdefault("RVC_CUDA_GRAPH", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["weight_root"] = RVC_WEIGHTS
os.environ["index_root"] = RVC_INDICES
os.environ["outside_index_root"] = RVC_INDICES
os.environ["rmvpe_root"] = os.path.join(RVC_DIR, "assets", "rmvpe")

if RVC_DIR not in sys.path:
    sys.path.insert(0, RVC_DIR)
os.chdir(RVC_DIR)

_EMIT_LOCK = threading.Lock()


def _safe_link(link, target, is_dir=True):
    if is_dir:
        os.makedirs(target, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.islink(link):
        if os.path.realpath(link) != os.path.realpath(target):
            os.unlink(link)
            os.symlink(target, link)
    elif not os.path.exists(link):
        os.symlink(target, link)


def ensure_workspace_links():
    for d in (RVC_WEIGHTS, RVC_INDICES, HUBERT_DIR, RMVPE_DIR, RVC_OUTPUT):
        os.makedirs(d, exist_ok=True)
    assets = os.path.join(RVC_DIR, "assets")
    os.makedirs(assets, exist_ok=True)
    _safe_link(os.path.join(assets, "hubert_base"), HUBERT_DIR, True)
    _safe_link(os.path.join(assets, "rmvpe"), RMVPE_DIR, True)
    if os.path.isfile(RMVPE_FILE) and not os.path.exists(os.path.join(assets, "rmvpe", "rmvpe.pt")):
        _safe_link(os.path.join(assets, "rmvpe", "rmvpe.pt"), RMVPE_FILE, False)
    _safe_link(os.path.join(assets, "weights"), RVC_WEIGHTS, True)
    _safe_link(os.path.join(assets, "indices"), RVC_INDICES, True)
    _safe_link(os.path.join(assets, "pretrained_v2"), os.path.join(RVC_PRETRAIN_ROOT, "pretrained_v2"), True)
    _safe_link(os.path.join(assets, "pretrained"), os.path.join(RVC_PRETRAIN_ROOT, "pretrained"), True)
    os.makedirs(RVC_TRAIN_ROOT, exist_ok=True)
    _safe_link(os.path.join(RVC_DIR, "logs"), RVC_TRAIN_ROOT, True)


def emit(event, **kw):
    obj = {"event": event}
    obj.update(kw)
    line = "@@JSON@@" + json.dumps(obj, ensure_ascii=False)
    with _EMIT_LOCK:
        print(line, flush=True)


def jprint(obj):
    line = "@@JSON@@" + json.dumps(obj, ensure_ascii=False)
    with _EMIT_LOCK:
        print(line, flush=True)


def log(msg):
    with _EMIT_LOCK:
        print(str(msg), file=sys.stderr, flush=True)


def assets_state():
    hubert_ok = all(
        os.path.isfile(os.path.join(HUBERT_DIR, n))
        for n in ("config.json", "preprocessor_config.json", "pytorch_model.bin")
    )
    rmvpe_ok = os.path.isfile(RMVPE_FILE)
    return {"hubert_base": hubert_ok, "rmvpe": rmvpe_ok, "ready": hubert_ok and rmvpe_ok}


def require_assets():
    st = assets_state()
    missing = []
    if not st["hubert_base"]:
        missing.append("hubert_base")
    if not st["rmvpe"]:
        missing.append("rmvpe")
    if missing:
        raise RuntimeError(
            "RVC 底模未安装：%s。请到「模型管理 → RVC 模型」从云端下载。" % "、".join(missing)
        )


def f0_methods():
    methods = ["rmvpe", "pm"]
    try:
        if importlib.util.find_spec("torchfcpe") is not None:
            methods.append("fcpe")
    except Exception:
        pass
    return methods


def list_weights_indices():
    weights = []
    if os.path.isdir(RVC_WEIGHTS):
        for fn in sorted(os.listdir(RVC_WEIGHTS)):
            if not fn.lower().endswith(".pth"):
                continue
            p = os.path.join(RVC_WEIGHTS, fn)
            if os.path.isfile(p):
                weights.append({"name": fn, "size": os.path.getsize(p)})
    indices = []
    if os.path.isdir(RVC_INDICES):
        for fn in sorted(os.listdir(RVC_INDICES)):
            if not fn.lower().endswith(".index"):
                continue
            p = os.path.join(RVC_INDICES, fn)
            if os.path.isfile(p):
                indices.append({"name": fn, "size": os.path.getsize(p), "trained": "trained" in fn.lower()})
    return weights, indices


def resolve_weight(name):
    if not name:
        raise RuntimeError("未选择 RVC 模型")
    p = name if os.path.isabs(name) else os.path.join(RVC_WEIGHTS, str(name))
    if not os.path.isfile(p):
        raise RuntimeError("RVC 模型不存在：" + str(name))
    return p


def resolve_index(name, weight_name, index_rate):
    if float(index_rate or 0) <= 0:
        return ""
    if name:
        p = name if os.path.isabs(name) else os.path.join(RVC_INDICES, str(name))
        if not os.path.isfile(p):
            raise RuntimeError("RVC 索引不存在：" + str(name))
    else:
        stem = os.path.splitext(os.path.basename(weight_name))[0].lower()
        cands = []
        if os.path.isdir(RVC_INDICES):
            for fn in os.listdir(RVC_INDICES):
                low = fn.lower()
                if not low.endswith(".index") or "trained" in low:
                    continue
                if stem in os.path.splitext(fn)[0].lower():
                    cands.append(fn)
        if not cands:
            raise RuntimeError("启用了索引检索但没有选择索引文件（或未找到与模型同名的 added_*.index）")
        p = os.path.join(RVC_INDICES, sorted(cands)[0])
    base = os.path.basename(p)
    if "trained" in base.lower():
        alt = os.path.join(os.path.dirname(p), base.replace("trained", "added"))
        if os.path.isfile(alt):
            return alt
        raise RuntimeError("索引必须使用 added_*.index，不能使用 trained_*.index")
    return os.path.abspath(p)


# ---------------------------------------------------------------------------
# 音频读写（PyAV 解码重采样 / soundfile 写 WAV/FLAC / PyAV 写 MP3）
# ---------------------------------------------------------------------------

def load_audio(path, sr=16000):
    import numpy as np
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise RuntimeError("输入音频不存在：" + path)
    try:
        import av
        container = av.open(path)
        try:
            if not container.streams.audio:
                raise RuntimeError("文件中没有音频流")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=int(sr))
            chunks = []
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    arr = out.to_ndarray()
                    chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
            for out in resampler.resample(None):
                arr = out.to_ndarray()
                chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(chunks).astype(np.float32, copy=False)
        finally:
            container.close()
    except Exception as e:
        try:
            import soundfile as sf
            import soxr
            data, orig_sr = sf.read(path, dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            if int(orig_sr) != int(sr):
                mono = soxr.resample(mono, int(orig_sr), int(sr), quality="VHQ")
            return np.asarray(mono, dtype=np.float32)
        except Exception:
            raise RuntimeError("音频解码失败：%s（%s）" % (os.path.basename(path), e))


def save_audio(path, audio, sr, fmt="wav"):
    import numpy as np
    fmt = (fmt or "wav").lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    if fmt in ("wav", "flac"):
        import soundfile as sf
        sf.write(path, audio, int(sr), format="FLAC" if fmt == "flac" else "WAV")
        return
    if fmt == "mp3":
        import av
        import soundfile as sf
        mp3_sr = int(sr)
        if mp3_sr not in (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000):
            import soxr
            mp3_sr = 44100 if mp3_sr < 44100 else 48000
            audio = np.asarray(soxr.resample(audio, int(sr), mp3_sr, quality="VHQ"), dtype=np.float32)
        tmp = path + ".tmp.wav"
        sf.write(tmp, audio, mp3_sr)
        try:
            ic = av.open(tmp)
            is_ = ic.streams.audio[0]
            oc = av.open(path, "w", format="mp3")
            ostream = oc.add_stream("libmp3lame", rate=mp3_sr)
            for fr in ic.decode(is_):
                for pkt in ostream.encode(fr):
                    oc.mux(pkt)
            for pkt in ostream.encode(None):
                oc.mux(pkt)
            oc.close()
            ic.close()
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
        return
    raise RuntimeError("不支持输出格式：" + fmt)


# ---------------------------------------------------------------------------
# 离线转换（官方 Pipeline）
# ---------------------------------------------------------------------------

def _cfg_obj(torch):
    class Cfg:
        pass
    c = Cfg()
    c.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    c.is_half = c.device.type == "cuda"
    c.dtype = torch.float16 if c.is_half else torch.float32
    c.cuda_graph = True
    # 官方 fp32（5G 显存）配置档
    c.x_pad, c.x_query, c.x_center, c.x_max = 1, 6, 38, 41
    return c


def cmd_infer(a):
    ensure_workspace_links()
    require_assets()
    import numpy as np
    import torch
    from infer.vc.pipeline import Pipeline
    from infer.module.models import (
        SynthesizerTrnMs256NSFsid, SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid, SynthesizerTrnMs768NSFsid_nono,
    )
    from infer.hubert import load_hubert_model

    weight_path = resolve_weight(a.get("model"))
    index_rate = float(a.get("indexRate", 0.75))
    index_rate = min(1.0, max(0.0, index_rate))
    index_path = resolve_index(a.get("index"), weight_path, index_rate)
    f0method = a.get("f0Method") or a.get("f0p") or "rmvpe"
    if f0method not in f0_methods():
        raise RuntimeError("当前环境不支持 F0 方法：%s" % f0method)
    pitch = int(round(float(a.get("pitch", 0))))
    rms_mix_rate = min(1.0, max(0.0, float(a.get("rmsMixRate", 1.0))))
    protect = min(0.5, max(0.0, float(a.get("protect", 0.33))))
    resample_sr = int(a.get("resampleSr") or 0)
    sid = int(a.get("speakerId") or 0)
    fmt = (a.get("format") or "wav").lower()
    inputs = [str(x) for x in (a.get("inputs") or ([] if not a.get("input") else [a.get("input")]))]
    if not inputs:
        raise RuntimeError("没有输入音频")
    for p in inputs:
        if not os.path.isfile(os.path.expanduser(p)):
            raise RuntimeError("输入音频不存在：" + p)
    out_dir = os.path.expanduser(a.get("output_dir") or RVC_OUTPUT)
    os.makedirs(out_dir, exist_ok=True)

    print("@@PROGRESS@@3|加载 RVC 模型与底模", flush=True)
    cfg = _cfg_obj(torch)
    cpt = torch.load(weight_path, map_location="cpu")
    try:
        tgt_sr = cpt["config"][-1]
        cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
        if_f0 = cpt.get("f0", 1)
        version = cpt.get("version", "v1")
        classes = {
            ("v1", 1): SynthesizerTrnMs256NSFsid,
            ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
            ("v2", 1): SynthesizerTrnMs768NSFsid,
            ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
        }
        net_g = classes.get((version, if_f0), SynthesizerTrnMs256NSFsid)(
            *cpt["config"], is_half=cfg.is_half
        )
        del net_g.enc_q
        net_g.load_state_dict(cpt["weight"], strict=False)
        net_g = net_g.eval().to(cfg.device)
        net_g = net_g.half() if cfg.is_half else net_g.float()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hubert = load_hubert_model(cfg.device, cfg.is_half)
        pipeline = Pipeline(tgt_sr, cfg)
    except Exception:
        raise RuntimeError("模型加载失败：\n" + traceback.format_exc())

    outputs = []
    total = len(inputs)
    for i, inp in enumerate(inputs):
        inp_abs = os.path.abspath(os.path.expanduser(inp))
        base_pct = 5 + i * 90.0 / total
        print("@@PROGRESS@@%.1f|转换 %s（%d/%d）" % (base_pct, os.path.basename(inp_abs), i + 1, total), flush=True)
        t0 = time.perf_counter()
        audio = load_audio(inp_abs, 16000)
        if audio.size == 0:
            raise RuntimeError("输入音频为空：" + inp_abs)
        audio_max = np.abs(audio).max() / 0.95
        if audio_max > 1:
            audio = audio / audio_max
        times = [0, 0, 0]
        audio_opt = pipeline.pipeline(
            hubert, net_g, sid, audio, times, pitch, f0method,
            index_path or "", index_rate, if_f0, tgt_sr,
            resample_sr, rms_mix_rate, version, protect,
        )
        out_sr = resample_sr if (resample_sr and tgt_sr != resample_sr and resample_sr >= 16000) else tgt_sr
        stem = os.path.splitext(os.path.basename(inp_abs))[0]
        tag = "%s_%skey_%s" % (stem, "+%d" % pitch if pitch > 0 else str(pitch), f0method)
        out_path = os.path.join(out_dir, tag + "." + fmt)
        n = 2
        while os.path.exists(out_path):
            out_path = os.path.join(out_dir, "%s_%d.%s" % (tag, n, fmt))
            n += 1
        save_audio(out_path, audio_opt, out_sr, fmt)
        elapsed = time.perf_counter() - t0
        dur = len(audio) / 16000.0
        outputs.append(out_path)
        print("@@PROGRESS@@%.1f|完成 %s（%.1fs，RTF %.3f）" % (base_pct + 90.0 / total, os.path.basename(out_path), elapsed, elapsed / max(dur, 1e-6)), flush=True)
    print("@@PROGRESS@@100|转换完成", flush=True)
    jprint({
        "ok": True, "outputs": outputs, "tgtSr": out_sr,
        "f0": f0method, "indexUsed": bool(index_path), "indexRate": index_rate,
        "version": version, "ifF0": if_f0, "device": str(cfg.device),
    })
    return 0


# ---------------------------------------------------------------------------
# 实时引擎（JSON worker 与 selftest 共用）
# ---------------------------------------------------------------------------

class RealtimeEngine:
    def __init__(self):
        self.cfg = None
        self.rvc = None
        self.stream = None
        self.active = False
        self.running = False
        self.samplerate = 0
        self.model_sr = 0
        self.channels = 1
        self.in_device = None
        self.out_device = None
        self.zc = 1
        self.block_frame = 0
        self.block_frame_16k = 0
        self.crossfade_frame = 0
        self.sola_buffer_frame = 0
        self.sola_search_frame = 0
        self.extra_frame = 0
        self.skip_head = 0
        self.return_length = 0
        self.block_time = 0.25
        self.crossfade_time = 0.05
        self.extra_time = 2.5
        self.threshold = -60.0
        self.rms_mix_rate = 0.0
        self.index_rate = 0.0
        self.f0method = "rmvpe"
        self.pitch = 0
        self.formant = 0.0
        self.run_token = 0
        self.history = deque(maxlen=80)
        self.initialized = False

    def _cfg(self):
        if self.cfg is None:
            import torch
            self.cfg = _cfg_obj(torch)
        return self.cfg

    def _import_torch(self):
        import torch
        import numpy as np
        import librosa
        import torch.nn.functional as F
        import torchaudio.transforms as tat
        from tools.cuda_graph import cuda_graph_enabled, run_cuda_graph, get_cuda_graph_stats
        return torch, np, librosa, F, tat, cuda_graph_enabled, run_cuda_graph, get_cuda_graph_stats

    # -- device / stream config -------------------------------------------------
    @staticmethod
    def _import_sd():
        import sounddevice as sd
        return sd

    def _resolve_devices(self, in_arg, out_arg):
        sd = self._import_sd()
        devs = sd.query_devices()
        defaults = sd.default.device
        try:
            def_in, def_out = defaults[0], defaults[1]
        except Exception:
            def_in = def_out = defaults
        # 兼容 sounddevice 返回 -1 的情况
        if def_in is None or int(def_in) < 0:
            def_in = next((i for i, d in enumerate(devs) if d["max_input_channels"] > 0), None)
        if def_out is None or int(def_out) < 0:
            def_out = next((i for i, d in enumerate(devs) if d["max_output_channels"] > 0), None)
        in_idx = def_in if in_arg in (None, "", "default", -1, "-1") else int(in_arg)
        out_idx = def_out if out_arg in (None, "", "default", -1, "-1") else int(out_arg)
        in_dev = sd.query_devices(in_idx)
        out_dev = sd.query_devices(out_idx)
        if in_dev["max_input_channels"] <= 0:
            raise RuntimeError("所选输入设备没有输入通道：%s" % in_dev["name"])
        if out_dev["max_output_channels"] <= 0:
            raise RuntimeError("所选输出设备没有输出通道：%s" % out_dev["name"])
        return in_idx, out_idx, in_dev, out_dev

    def _pick_samplerate(self, sd, in_idx, out_idx, out_dev, out_ch, model_sr):
        candidates = []
        for sr in (model_sr, int(float(out_dev.get("default_samplerate") or 0)), 48000, 44100):
            if sr and sr not in candidates:
                candidates.append(sr)
        errors = []
        for sr in candidates:
            try:
                sd.check_input_settings(device=in_idx, channels=1, dtype="float32", samplerate=sr)
                sd.check_output_settings(device=out_idx, channels=out_ch, dtype="float32", samplerate=sr)
                return sr
            except Exception as e:
                errors.append("%s: %s" % (sr, e))
        raise RuntimeError("输入/输出设备没有共同支持的采样率（尝试 %s）。请在系统音频 MIDI 中统一采样率，或改选设备。" % "; ".join(errors))

    # -- engine preparation -----------------------------------------------------
    def prepare(self, a, need_device=True, token=None):
        ensure_workspace_links()
        require_assets()
        torch, np, librosa, F, tat, cuda_graph_enabled, run_cuda_graph, get_cuda_graph_stats = self._import_torch()
        cfg = self._cfg()

        weight_path = resolve_weight(a.get("model"))
        index_rate = float(a.get("indexRate", 0.0))
        index_rate = min(1.0, max(0.0, index_rate))
        index_path = resolve_index(a.get("index"), weight_path, index_rate)
        f0method = a.get("f0method") or a.get("f0Method") or "rmvpe"
        if f0method not in f0_methods():
            raise RuntimeError("当前环境不支持 F0 方法：%s" % f0method)
        pitch = int(round(float(a.get("pitch", 0))))
        formant = float(a.get("formant", 0.0))
        self.block_time = min(2.0, max(0.02, float(a.get("blockTime", 0.25))))
        self.crossfade_time = min(0.3, max(0.01, float(a.get("crossfadeTime", 0.05))))
        self.extra_time = min(4.0, max(0.1, float(a.get("extraTime", 2.5))))
        self.threshold = float(a.get("threshold", -60.0))
        self.rms_mix_rate = min(1.0, max(0.0, float(a.get("rmsMixRate", 0.0))))
        self.index_rate = index_rate
        self.f0method = f0method
        self.pitch = pitch
        self.formant = formant

        emit("status", state="loading", message="正在加载 RVC 模型…")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        from infer import rtrvc as rvc_for_realtime
        last = self.rvc
        rvc = rvc_for_realtime.RVC(
            pitch, formant, weight_path, index_path, index_rate, cfg, last
        )
        if getattr(rvc, "net_g", None) is None or not hasattr(rvc, "tgt_sr"):
            self.rvc = None
            raise RuntimeError("RVC 模型加载失败：请确认 .pth 是有效 RVC 模型、索引为 added_*.index")
        if token is not None and token != self.run_token:
            return False
        self.rvc = rvc
        self.model_sr = int(rvc.tgt_sr)

        # 设备与采样率
        if need_device:
            sd = self._import_sd()
            in_idx, out_idx, in_dev, out_dev = self._resolve_devices(a.get("inDevice"), a.get("outDevice"))
            self.in_device, self.out_device = in_idx, out_idx
            out_ch = max(1, min(2, int(out_dev["max_output_channels"])))
            sr = self._pick_samplerate(sd, in_idx, out_idx, out_dev, out_ch, self.model_sr)
            self.channels = out_ch
        else:
            self.in_device, self.out_device = None, None
            out_ch = 1
            self.channels = 1
            sr = int(a.get("samplerate") or self.model_sr)
        self.samplerate = sr

        zc = sr // 100
        self.zc = zc
        self.block_frame = int(np.round(self.block_time * sr / zc)) * zc
        self.block_frame_16k = 160 * self.block_frame // zc
        self.crossfade_frame = int(np.round(self.crossfade_time * sr / zc)) * zc
        self.sola_buffer_frame = min(self.crossfade_frame, 4 * zc)
        self.sola_search_frame = zc
        self.extra_frame = int(np.round(self.extra_time * sr / zc)) * zc
        dev = cfg.device
        self.input_wav = torch.zeros(
            self.extra_frame + self.crossfade_frame + self.sola_search_frame + self.block_frame,
            device=dev, dtype=torch.float32,
        )
        self.input_wav_res = torch.zeros(160 * self.input_wav.shape[0] // zc, device=dev, dtype=torch.float32)
        self.rms_buffer = np.zeros(4 * zc, dtype="float32")
        self.sola_buffer = torch.zeros(self.sola_buffer_frame, device=dev, dtype=torch.float32)
        self.sola_den_kernel = torch.ones(1, 1, self.sola_buffer_frame, device=dev, dtype=torch.float32)
        self.output_buffer = self.input_wav.clone()
        self.skip_head = self.extra_frame // zc
        self.return_length = (
            self.block_frame + self.sola_buffer_frame + self.sola_search_frame
        ) // zc
        self.fade_in_window = (
            torch.sin(0.5 * np.pi * torch.linspace(0.0, 1.0, steps=max(1, self.sola_buffer_frame), device=dev, dtype=torch.float32)) ** 2
        )
        self.fade_out_window = 1 - self.fade_in_window
        self.resampler = tat.Resample(orig_freq=sr, new_freq=16000, dtype=torch.float32).to(dev)
        if self.model_sr != sr:
            self.resampler2 = tat.Resample(orig_freq=self.model_sr, new_freq=sr, dtype=torch.float32).to(dev)
        else:
            self.resampler2 = None

        if token is not None and token != self.run_token:
            return False
        emit("status", state="warming", message="正在预热 CUDA Graph…")
        self._prewarm()
        if token is not None and token != self.run_token:
            return False
        self.initialized = True
        return True

    def _prewarm(self):
        torch, np, librosa, F, tat, cuda_graph_enabled, run_cuda_graph, get_cuda_graph_stats = self._import_torch()
        cfg = self.cfg
        if not cuda_graph_enabled(cfg.device):
            emit("status", state="warm-skip", message="CUDA Graph 未启用（eager 模式）")
            return
        try:
            samples = self.input_wav_res.shape[0]
            phase = torch.arange(samples, device=cfg.device, dtype=torch.float32)
            probe = 0.05 * torch.sin(2 * np.pi * 220.0 * phase / 16000.0)
            self.input_wav_res.copy_(probe)
            # Resampler 兼容层是 CPU soxr 实现，不进 CUDA Graph，直接热身
            self.resampler(self.input_wav[-self.block_frame - 2 * self.zc:])
            inferred = self.rvc.infer(
                self.input_wav_res, self.block_frame_16k, self.skip_head,
                self.return_length, self.f0method,
            )
            if self.resampler2 is not None:
                self.resampler2(inferred)
            # 完整 block 路径预热：SOLA / rms 包络 / argmax / fade，避免首块出现 200ms+ 首次编译卡顿
            self.input_wav.zero_()
            self.input_wav_res.zero_()
            self.output_buffer.zero_()
            self.sola_buffer.zero_()
            self.rms_buffer[:] = 0
            self.rvc.cache_pitch.zero_()
            self.rvc.cache_pitchf.zero_()
            self.process_block(np.zeros(self.block_frame, dtype=np.float32))
            torch.cuda.synchronize(cfg.device)
            stats = {}
            for name, owner in (("hubert", getattr(self.rvc, "model", None)),
                                ("rmvpe", getattr(self.rvc, "model_rmvpe", None)),
                                ("synth", getattr(self.rvc, "net_g", None))):
                if owner is not None:
                    try:
                        stats[name] = get_cuda_graph_stats(owner)
                    except Exception:
                        pass
            rmvpe_obj = getattr(self.rvc, "model_rmvpe", None)
            if rmvpe_obj is not None:
                for sub in ("model", "mel_extractor"):
                    obj = getattr(rmvpe_obj, sub, None)
                    if obj is not None:
                        try:
                            stats["rmvpe_" + sub] = get_cuda_graph_stats(obj)
                        except Exception:
                            pass
            emit("status", state="warmed", message="CUDA Graph 预热完成", graphStats=stats)
        except Exception:
            log("CUDA Graph 预热异常（回退 eager）：\n" + traceback.format_exc())
            emit("status", state="warm-fallback", message="CUDA Graph 预热异常，已回退 eager")
        finally:
            self.input_wav.zero_()
            self.input_wav_res.zero_()
            self.output_buffer.zero_()
            self.sola_buffer.zero_()
            if self.rvc is not None:
                self.rvc.cache_pitch.zero_()
                self.rvc.cache_pitchf.zero_()
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize(self.cfg.device)
            except Exception:
                pass

    # -- audio processing -------------------------------------------------------
    def process_block(self, indata_mono):
        torch, np, librosa, F, tat, cuda_graph_enabled, run_cuda_graph, get_cuda_graph_stats = self._import_torch()
        dev = self.cfg.device
        zc = self.zc
        indata = np.ascontiguousarray(np.asarray(indata_mono, dtype=np.float32).reshape(-1))
        # 阈值门限（对齐官方 realtime_gui.audio_callback）
        if self.threshold > -60:
            indata = np.append(self.rms_buffer, indata)
            rms = librosa.feature.rms(y=indata, frame_length=4 * zc, hop_length=zc)[:, 2:]
            self.rms_buffer[:] = indata[-4 * zc:]
            indata = indata[2 * zc - zc // 2:]
            db_th = librosa.amplitude_to_db(rms, ref=1.0)[0] < self.threshold
            for i in range(db_th.shape[0]):
                if db_th[i]:
                    indata[i * zc:(i + 1) * zc] = 0
            indata = indata[zc // 2:]
        # 输入只保留最近 block_frame 点；如果传入块长不等于 block_frame 则截断/补齐
        if indata.shape[0] != self.block_frame:
            if indata.shape[0] > self.block_frame:
                indata = indata[-self.block_frame:]
            else:
                indata = np.pad(indata, (self.block_frame - indata.shape[0], 0))
        self.input_wav[:-self.block_frame] = self.input_wav[self.block_frame:].clone()
        self.input_wav[-self.block_frame:] = torch.from_numpy(indata).to(dev)
        self.input_wav_res[:-self.block_frame_16k] = self.input_wav_res[self.block_frame_16k:].clone()
        resample_input = self.input_wav[-self.block_frame - 2 * zc:]
        res = self.resampler(resample_input)
        self.input_wav_res[-160 * (self.block_frame // zc + 1):] = res[160:]

        infer_wav = self.rvc.infer(
            self.input_wav_res, self.block_frame_16k, self.skip_head,
            self.return_length, self.f0method,
        )
        if self.resampler2 is not None:
            infer_wav = self.resampler2(infer_wav)

        # 音量包络混合
        if self.rms_mix_rate < 1:
            input_wav = self.input_wav[self.extra_frame:]
            rms1 = librosa.feature.rms(
                y=input_wav[:infer_wav.shape[0]].cpu().numpy(),
                frame_length=4 * zc, hop_length=zc,
            )
            rms1 = torch.from_numpy(rms1).to(dev)
            rms1 = F.interpolate(rms1.unsqueeze(0), size=infer_wav.shape[0] + 1, mode="linear", align_corners=True)[0, 0, :-1]
            rms2 = librosa.feature.rms(
                y=infer_wav[:].cpu().numpy(), frame_length=4 * zc, hop_length=zc,
            )
            rms2 = torch.from_numpy(rms2).to(dev)
            rms2 = F.interpolate(rms2.unsqueeze(0), size=infer_wav.shape[0] + 1, mode="linear", align_corners=True)[0, 0, :-1]
            rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-3)
            infer_wav = infer_wav * torch.pow(rms1 / rms2, 1.0 - self.rms_mix_rate)

        # SOLA（用 unfold + 矩阵乘替代 conv1d，避免 cuDNN 小核配置在 sm_75 上偶发不支持）
        infer_wav = infer_wav.contiguous()
        sola_len = self.sola_buffer_frame
        win = infer_wav[: sola_len + self.sola_search_frame].unfold(0, sola_len, 1)
        cor_nom = win @ self.sola_buffer
        cor_den = torch.sqrt((win * win).sum(dim=1) + 1e-8)
        sola_offset = int(torch.argmax(cor_nom / cor_den).item())
        infer_wav = infer_wav[sola_offset:]
        infer_wav[: self.sola_buffer_frame] = infer_wav[: self.sola_buffer_frame] * self.fade_in_window + self.sola_buffer * self.fade_out_window
        self.sola_buffer[:] = infer_wav[self.block_frame: self.block_frame + self.sola_buffer_frame]
        out = infer_wav[: self.block_frame]
        return out

    def _audio_callback(self, indata, outdata, frames, times, status):
        if not self.active or self.rvc is None:
            outdata.fill(0)
            return
        try:
            t0 = time.perf_counter()
            mono = indata[:, 0] if indata.ndim > 1 else indata
            out = self.process_block(mono)
            arr = out.repeat(self.channels, 1).t().cpu().numpy()
            outdata[:] = arr
            ms = (time.perf_counter() - t0) * 1000.0
            self.history.append(ms)
            self._last_cb_ms = ms
            emit("metrics", ms=round(ms, 1), blockMs=round(self.block_time * 1000, 1),
                 samplerate=self.samplerate, target=self.model_sr, active=True)
        except Exception:
            outdata.fill(0)
            if not getattr(self, "_cb_err_logged", False):
                self._cb_err_logged = True
                log("实时回调异常：\n" + traceback.format_exc())
                emit("error", message="实时推理异常：" + traceback.format_exc().splitlines()[-1])

    # -- stream control ---------------------------------------------------------
    def start_stream(self):
        sd = self._import_sd()
        self.active = True
        self._cb_err_logged = False
        self.history.clear()
        stream = sd.Stream(
            device=(self.in_device, self.out_device) if self.in_device is not None else None,
            samplerate=self.samplerate,
            blocksize=self.block_frame,
            dtype="float32",
            channels=(1, self.channels) if self.in_device is not None else self.channels,
            callback=self._audio_callback,
        )
        stream.start()
        self.stream = stream

    def stop_stream(self):
        self.active = False
        st = self.stream
        self.stream = None
        if st is not None:
            try:
                st.abort()
            except Exception:
                pass
            try:
                st.close()
            except Exception:
                pass

    def update_params(self, a):
        if self.rvc is None:
            return False
        if "pitch" in a:
            self.pitch = int(round(float(a["pitch"])))
            self.rvc.change_key(self.pitch)
        if "formant" in a:
            self.formant = float(a["formant"])
            self.rvc.change_formant(self.formant)
        if "indexRate" in a:
            new_rate = min(1.0, max(0.0, float(a["indexRate"])))
            if new_rate == 0:
                self.rvc.index_rate = 0.0
            else:
                if not getattr(self.rvc, "index_path", ""):
                    raise RuntimeError("当前启动未加载索引文件，需停止后重新选择索引再启动")
                self.rvc.change_index_rate(new_rate)
            self.index_rate = new_rate
        if "rmsMixRate" in a:
            self.rms_mix_rate = min(1.0, max(0.0, float(a["rmsMixRate"])))
        if "threshold" in a:
            self.threshold = float(a["threshold"])
        if "f0method" in a or "f0Method" in a:
            m = a.get("f0method") or a.get("f0Method")
            if m not in f0_methods():
                raise RuntimeError("当前环境不支持 F0 方法：%s" % m)
            self.f0method = m
        return True

    def latency_info(self):
        algo = self.block_time * 1000.0 + self.crossfade_time * 1000.0 + 10.0
        e2e = self.block_time * 2000.0 + self.crossfade_time * 1000.0 + 10.0
        return {
            "blockMs": round(self.block_time * 1000, 1),
            "crossfadeMs": round(self.crossfade_time * 1000, 1),
            "extraMs": round(self.extra_time * 1000, 1),
            "algoLatencyMs": round(algo, 1),
            "e2eEstimateMs": round(e2e, 1),
            "samplerate": self.samplerate,
            "modelSr": self.model_sr,
            "inDevice": self.in_device,
            "outDevice": self.out_device,
            "channels": self.channels,
        }


# ---------------------------------------------------------------------------
# 一次性命令
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 训练（数据切分 / 音高与特征提取 / 训练 / 索引）
# ---------------------------------------------------------------------------

_TRAIN_AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma")

def _train_exp_name(raw):
    name = str(raw or "").strip()
    if not name:
        raise RuntimeError("请填写实验名称")
    if len(name) > 64:
        raise RuntimeError("实验名称过长（最多 64 个字符）")
    if name in (".", "..") or "/" in name or "\\" in name or ":" in name:
        raise RuntimeError("实验名称不能包含路径分隔符或冒号")
    if name == "mute" or name.startswith("."):
        raise RuntimeError("实验名称不能使用保留名 mute 或以 . 开头")
    return name

def _train_exp_dir(exp):
    d = os.path.join(RVC_TRAIN_ROOT, exp)
    os.makedirs(d, exist_ok=True)
    return d

def _train_audio_files(dataset_dir):
    dataset_dir = os.path.abspath(os.path.expanduser(str(dataset_dir or "").strip()))
    if not dataset_dir:
        raise RuntimeError("请填写训练数据集目录")
    if not os.path.isdir(dataset_dir):
        raise RuntimeError("数据集目录不存在：" + dataset_dir)
    files = [n for n in sorted(os.listdir(dataset_dir))
             if os.path.isfile(os.path.join(dataset_dir, n)) and n.lower().endswith(_TRAIN_AUDIO_EXT)]
    if not files:
        raise RuntimeError("数据集目录下没有音频文件；请直接把 wav/flac/mp3 等音频放到该目录（不要嵌套子文件夹）")
    return dataset_dir, files

def _run_train_subprocess(cmd, title):
    import subprocess
    print("[%s] 启动：%s" % (title, " ".join(os.path.basename(str(c)) if i == 0 else str(c) for i, c in enumerate(cmd))), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = RVC_DIR + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.Popen(cmd, cwd=RVC_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    tail = []
    try:
        for line in iter(p.stdout.readline, ""):
            line = line.rstrip("\r\n")
            if line:
                print(line, flush=True)
                tail.append(line)
                if len(tail) > 40:
                    tail.pop(0)
    finally:
        try:
            p.stdout.close()
        except Exception:
            pass
    code = p.wait()
    if code != 0:
        raise RuntimeError("%s失败（退出码 %s）：%s" % (title, code, " / ".join(tail[-6:]) if tail else "无输出"))

def _count_dir_files(d, exts):
    if not os.path.isdir(d):
        return 0
    return sum(1 for n in os.listdir(d) if os.path.isfile(os.path.join(d, n)) and n.lower().endswith(exts))

def cmd_train_info(a=None):
    ensure_workspace_links()
    exps = []
    if os.path.isdir(RVC_TRAIN_ROOT):
        for name in sorted(os.listdir(RVC_TRAIN_ROOT)):
            d = os.path.join(RVC_TRAIN_ROOT, name)
            if name == "mute" or name.startswith(".") or not os.path.isdir(d):
                continue
            gt = _count_dir_files(os.path.join(d, "0_gt_wavs"), (".wav",))
            feat768 = _count_dir_files(os.path.join(d, "3_feature768"), (".npy",))
            feat256 = _count_dir_files(os.path.join(d, "3_feature256"), (".npy",))
            f0n = _count_dir_files(os.path.join(d, "2a_f0"), (".npy",))
            step = "empty"
            if os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "filelist.txt")):
                step = "configured"
            if os.path.isfile(os.path.join(d, "added.index")) or any(x.startswith("added_") and x.endswith(".index") for x in (os.listdir(d) if os.path.isdir(d) else [])):
                step = "indexed"
            weight = os.path.join(RVC_WEIGHTS, name + ".pth")
            exps.append({
                "name": name, "gt": gt, "feature768": feat768, "feature256": feat256, "f0": f0n,
                "step": step, "weight": os.path.isfile(weight), "weightPath": weight if os.path.isfile(weight) else "",
            })
    _, files = (None, [])
    try:
        _, files = _train_audio_files(RVC_TRAIN_DATASET)
    except Exception:
        pass
    mute_ok = os.path.isfile(os.path.join(RVC_TRAIN_ROOT, "mute", "0_gt_wavs", "mute40k.wav"))
    jprint({
        "ok": True, "experiments": exps, "datasetDir": RVC_TRAIN_DATASET,
        "datasetCount": len(files), "trainDir": RVC_TRAIN_ROOT, "muteInstalled": mute_ok,
    })
    return 0

def cmd_train_preprocess(a):
    exp = _train_exp_name(a.get("exp"))
    dataset_dir, files = _train_audio_files(a.get("datasetDir") or RVC_TRAIN_DATASET)
    sr = str(a.get("sr") or "40k")
    if sr not in ("32k", "40k", "48k"):
        raise RuntimeError("不支持的采样率：" + sr)
    n_p = max(1, min(8, int(a.get("workers") or 1)))
    exp_dir = _train_exp_dir(exp)
    print("[数据预处理] 数据集：%s（%d 个音频）→ 实验：%s | 采样率：%s" % (dataset_dir, len(files), exp, sr), flush=True)
    print("@@PROGRESS@@|2|数据预处理：切分音频", flush=True)
    sr_num = int(sr[:-1]) * 1000
    _run_train_subprocess([sys.executable, "-u", "-m", "train.preprocess", dataset_dir, str(sr_num), str(n_p), exp_dir, "True", "3.7"], "数据预处理")
    print("@@PROGRESS@@|100|数据预处理完成", flush=True)
    jprint({"ok": True, "message": "数据预处理完成", "exp": exp, "expDir": exp_dir})
    return 0

def cmd_train_extract(a):
    exp = _train_exp_name(a.get("exp"))
    version = str(a.get("version") or "v2")
    if version not in ("v1", "v2"):
        raise RuntimeError("不支持的 RVC 版本：" + version)
    use_f0 = bool(a.get("f0", True))
    f0_method = str(a.get("f0Method") or "rmvpe").lower()
    if f0_method not in ("pm", "rmvpe"):
        raise RuntimeError("不支持的音高提取算法：" + f0_method)
    workers = max(1, min(8, int(a.get("workers") or 1)))
    exp_dir = _train_exp_dir(exp)
    gt_dir = os.path.join(exp_dir, "0_gt_wavs")
    if _count_dir_files(gt_dir, (".wav",)) == 0:
        raise RuntimeError("尚未完成数据预处理：没有找到 0_gt_wavs 音频")
    print("@@PROGRESS@@|2|" + ("特征提取：音高 F0" if use_f0 else "特征提取：HuBERT"), flush=True)
    if use_f0:
        if f0_method == "rmvpe" and a.get("useCuda", True):
            # 优先 CUDA（sm75 fp16），失败则退回 CPU 模式
            code = _run_train_subprocess_allow_fail(
                [sys.executable, "-u", "-m", "train.dataset.extract_f0", "cuda", "1", "0", "0", exp_dir, "True"], "音高 F0 提取（GPU）")
            if code != 0:
                print("[音高提取] GPU 模式失败，改用 CPU 模式重试…", flush=True)
                _run_train_subprocess(
                    [sys.executable, "-u", "-m", "train.dataset.extract_f0", "cpu", exp_dir, str(workers), f0_method], "音高 F0 提取（CPU）")
        else:
            _run_train_subprocess(
                [sys.executable, "-u", "-m", "train.dataset.extract_f0", "cpu", exp_dir, str(workers), f0_method], "音高 F0 提取（CPU）")
    print("@@PROGRESS@@|55|特征提取：HuBERT", flush=True)
    _run_train_subprocess(
        [sys.executable, "-u", "-m", "train.dataset.extract_hubert_feature", "cpu", "1", "0", exp_dir, version, "True"], "HuBERT 特征提取")
    print("@@PROGRESS@@|100|音高与特征提取完成", flush=True)
    jprint({"ok": True, "message": "特征提取完成", "exp": exp})
    return 0

def _run_train_subprocess_allow_fail(cmd, title):
    import subprocess
    print("[%s] 启动…" % title, flush=True)
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = RVC_DIR + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.Popen(cmd, cwd=RVC_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    try:
        for line in iter(p.stdout.readline, ""):
            line = line.rstrip("\r\n")
            if line:
                print(line, flush=True)
    finally:
        try: p.stdout.close()
        except Exception: pass
    return p.wait()

def _prepare_train_config(exp, exp_dir, sr, version):
    import json as _json
    cfg_src = os.path.join(RVC_DIR, "configs", "v1", sr + ".json") if (version == "v1" or sr == "40k") else os.path.join(RVC_DIR, "configs", "v2", sr + ".json")
    if not os.path.isfile(cfg_src):
        raise RuntimeError("找不到训练配置模板：" + cfg_src)
    cfg_dst = os.path.join(exp_dir, "config.json")
    with open(cfg_src, "r", encoding="utf8") as f:
        cfg = _json.load(f)
    cfg["data"]["training_files"] = os.path.join(exp_dir, "filelist.txt")
    cfg["data"]["validation_files"] = os.path.join(exp_dir, "filelist.txt")
    with open(cfg_dst, "w", encoding="utf8") as f:
        _json.dump(cfg, f, ensure_ascii=False, indent=2)

def cmd_train_model(a):
    exp = _train_exp_name(a.get("exp"))
    version = str(a.get("version") or "v2")
    if version not in ("v1", "v2"):
        raise RuntimeError("不支持的 RVC 版本：" + version)
    sr = str(a.get("sr") or "40k")
    if sr not in ("32k", "40k", "48k"):
        raise RuntimeError("不支持的采样率：" + sr)
    if version == "v1" and sr == "32k":
        raise RuntimeError("RVC v1 不支持 32k，请选择 40k 或 48k")
    use_f0 = bool(a.get("f0", True))
    batch_size = max(1, min(64, int(a.get("batchSize") or 4)))
    total_epoch = max(1, min(100000, int(a.get("totalEpoch") or 100)))
    save_every = max(1, min(total_epoch, int(a.get("saveEvery") or 10)))
    if_latest = 1 if bool(a.get("latestOnly", False)) else 0
    cache_gpu = 1 if bool(a.get("cacheGpu", False)) else 0
    save_every_weights = 1 if bool(a.get("saveEveryWeights", False)) else 0
    exp_dir = _train_exp_dir(exp)
    gt_dir = os.path.join(exp_dir, "0_gt_wavs")
    feature_dir = os.path.join(exp_dir, "3_feature256" if version == "v1" else "3_feature768")
    f0_dir = os.path.join(exp_dir, "2a_f0")
    f0nsf_dir = os.path.join(exp_dir, "2b-f0nsf")
    gt_names = set(os.path.splitext(n)[0] for n in os.listdir(gt_dir) if n.endswith(".wav")) if os.path.isdir(gt_dir) else set()
    feat_names = set(os.path.splitext(n)[0] for n in os.listdir(feature_dir) if n.endswith(".npy")) if os.path.isdir(feature_dir) else set()
    names = gt_names & feat_names
    if use_f0:
        f0_names = set(n[:-8] for n in os.listdir(f0_dir) if n.endswith(".wav.npy")) if os.path.isdir(f0_dir) else set()
        nsf_names = set(n[:-8] for n in os.listdir(f0nsf_dir) if n.endswith(".wav.npy")) if os.path.isdir(f0nsf_dir) else set()
        names &= f0_names & nsf_names
    names = sorted(names)
    if not names:
        raise RuntimeError("没有可用于训练的有效音频，请先完成数据预处理和特征提取")
    mute_root = os.path.join(RVC_TRAIN_ROOT, "mute")
    mute_wav = os.path.join(mute_root, "0_gt_wavs", "mute%s.wav" % sr)
    fea_dim = 256 if version == "v1" else 768
    mute_feat = os.path.join(mute_root, "3_feature%d" % fea_dim, "mute.npy")
    need_mute = [mute_wav, mute_feat] + ([os.path.join(mute_root, "2a_f0", "mute.wav.npy"), os.path.join(mute_root, "2b-f0nsf", "mute.wav.npy")] if use_f0 else [])
    if not all(os.path.isfile(p) for p in need_mute):
        raise RuntimeError("缺少 RVC 训练静音样本（mute）；请到「环境依赖 → RVC 依赖」下载「RVC 训练静音样本（mute.zip）」")
    from random import shuffle
    opt = []
    if use_f0:
        for name in names:
            opt.append("%s/%s.wav|%s/%s.npy|%s/%s.wav.npy|%s/%s.wav.npy|0" % (
                gt_dir, name, feature_dir, name, f0_dir, name, f0nsf_dir, name))
        for _ in range(2):
            opt.append("%s|%s|%s|%s|0" % (mute_wav, mute_feat,
                       os.path.join(mute_root, "2a_f0", "mute.wav.npy"),
                       os.path.join(mute_root, "2b-f0nsf", "mute.wav.npy")))
    else:
        for name in names:
            opt.append("%s/%s.wav|%s/%s.npy|0" % (gt_dir, name, feature_dir, name))
        for _ in range(2):
            opt.append("%s|%s|0" % (mute_wav, mute_feat))
    shuffle(opt)
    with open(os.path.join(exp_dir, "filelist.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(opt))
    _prepare_train_config(exp, exp_dir, sr, version)
    # 预训练底模
    pre_dir = "pretrained_v2" if version == "v2" else "pretrained"
    prefix = "f0" if use_f0 else ""
    pg = os.path.join("assets", pre_dir, "%sG%s.pth" % (prefix, sr))
    pd = os.path.join("assets", pre_dir, "%sD%s.pth" % (prefix, sr))
    if os.path.isfile(os.path.join(RVC_DIR, pg)) and os.path.isfile(os.path.join(RVC_DIR, pd)):
        print("[模型训练] 使用预训练底模：%s / %s" % (pg, pd), flush=True)
    else:
        print("[模型训练] 未找到 %s/%s 预训练底模，将从随机权重开始训练（可在环境依赖页下载）" % (prefix + "G" + sr, prefix + "D" + sr), flush=True)
        pg = pd = ""
    for k in ("preprocess", "extract_f0"):
        pass
    _run_train_subprocess([sys.executable, "-u", "-m", "train.train",
        "-e", exp, "-sr", sr, "-f0", "1" if use_f0 else "0", "-bs", str(batch_size),
        "-te", str(total_epoch), "-se", str(save_every), "-l", str(if_latest), "-c", str(cache_gpu),
        "-sw", str(save_every_weights), "-v", version, "-g", "0",
        "-pg", pg, "-pd", pd], "模型训练")
    weight = os.path.join(RVC_WEIGHTS, exp + ".pth")
    jprint({"ok": True, "message": "模型训练完成", "exp": exp, "weight": weight,
            "weightExists": os.path.isfile(weight), "samples": len(names)})
    return 0

def cmd_train_index(a):
    exp = _train_exp_name(a.get("exp"))
    version = str(a.get("version") or "v2")
    if version not in ("v1", "v2"):
        raise RuntimeError("不支持的 RVC 版本：" + version)
    exp_dir = _train_exp_dir(exp)
    feature_dir = os.path.join(exp_dir, "3_feature256" if version == "v1" else "3_feature768")
    if _count_dir_files(feature_dir, (".npy",)) == 0:
        raise RuntimeError("尚未完成特征提取，无法训练索引")
    n_cpu = max(1, min(16, int(a.get("workers") or 4)))
    _run_train_subprocess([sys.executable, "-u", "-m", "train.train_index", exp, version, RVC_INDICES, str(n_cpu)], "特征检索索引")
    jprint({"ok": True, "message": "索引训练完成", "exp": exp, "indexDir": RVC_INDICES})
    return 0

def cmd_train_all(a):
    exp = _train_exp_name(a.get("exp"))
    steps = [
        ("preprocess", lambda: cmd_train_preprocess(a)),
        ("extract", lambda: cmd_train_extract(a)),
        ("train", lambda: cmd_train_model(a)),
        ("index", lambda: cmd_train_index(a)),
    ]
    for name, fn in steps:
        print("@@PROGRESS@@|0|一键训练：" + name, flush=True)
        fn()
    jprint({"ok": True, "message": "一键训练完成", "exp": exp})
    return 0


def cmd_list(a=None):
    ensure_workspace_links()
    weights, indices = list_weights_indices()
    jprint({
        "ok": True,
        "weights": weights,
        "indices": indices,
        "assets": assets_state(),
        "f0Methods": f0_methods(),
        "paths": {"weights": RVC_WEIGHTS, "indices": RVC_INDICES, "pretrain": RVC_PRETRAIN},
    })
    return 0


def cmd_assets(a=None):
    ensure_workspace_links()
    jprint({"ok": True, "assets": assets_state(), "f0Methods": f0_methods(),
            "pretrain_dir": RVC_PRETRAIN})
    return 0


def cmd_devices(a=None):
    sd = RealtimeEngine._import_sd()
    devs = sd.query_devices()
    hostapis = sd.query_hostapis()
    defaults = sd.default.device
    try:
        def_in, def_out = defaults[0], defaults[1]
    except Exception:
        def_in = def_out = defaults
    if def_in is None or int(def_in) < 0:
        def_in = next((i for i, d in enumerate(devs) if d["max_input_channels"] > 0), -1)
    if def_out is None or int(def_out) < 0:
        def_out = next((i for i, d in enumerate(devs) if d["max_output_channels"] > 0), -1)
    inputs = []
    outputs = []
    for i, d in enumerate(devs):
        api = hostapis[d["hostapi"]]["name"] if 0 <= d.get("hostapi", -1) < len(hostapis) else ""
        row = {
            "id": i, "name": d["name"], "hostApi": api,
            "channels": int(d["max_input_channels"] if d["max_input_channels"] > 0 else d["max_output_channels"]),
            "defaultSr": int(float(d["default_samplerate"])),
            "isDefault": bool(i == def_in or i == def_out),
        }
        if d["max_input_channels"] > 0:
            inputs.append(dict(row, default=bool(i == def_in)))
        if d["max_output_channels"] > 0:
            outputs.append(dict(row, default=bool(i == def_out)))
    jprint({"ok": True, "inputs": inputs, "outputs": outputs,
            "defaultInput": int(def_in), "defaultOutput": int(def_out), "hostApi": "Core Audio" if any(h["name"] == "Core Audio" for h in hostapis) else (hostapis[0]["name"] if hostapis else "")})
    return 0


def cmd_selftest(a):
    engine = RealtimeEngine()
    t0 = time.perf_counter()
    engine.prepare(a, need_device=False)
    load_s = time.perf_counter() - t0
    inp = os.path.abspath(os.path.expanduser(a.get("input", "")))
    outp = os.path.abspath(os.path.expanduser(a.get("output", "/tmp/rvc_selftest.wav")))
    wav = load_audio(inp, engine.samplerate)
    block = engine.block_frame
    if wav.size == 0:
        raise RuntimeError("测试输入为空")
    cfg = engine.cfg
    import torch
    times = []
    out_chunks = []
    total_blocks = int(math.ceil(len(wav) / float(block)))
    t_start = time.perf_counter()
    for i in range(total_blocks):
        seg = wav[i * block:(i + 1) * block]
        if seg.shape[0] < block:
            seg = __import__("numpy").pad(seg, (0, block - seg.shape[0]))
        t1 = time.perf_counter()
        with torch.no_grad():
            out = engine.process_block(seg)
        if cfg.device.type == "cuda":
            torch.cuda.synchronize(cfg.device)
        times.append((time.perf_counter() - t1) * 1000.0)
        out_chunks.append(out.detach().float().cpu().numpy())
    total_s = time.perf_counter() - t_start
    import numpy as np
    out_all = np.concatenate(out_chunks)[: len(wav)] if out_chunks else np.zeros(0, dtype=np.float32)
    save_audio(outp, out_all, engine.samplerate, "wav")
    ts = sorted(times)
    def pct(p):
        if not ts:
            return 0.0
        return round(ts[min(len(ts) - 1, int(round((len(ts) - 1) * p)))], 2)
    # CUDA Graph 统计
    from tools.cuda_graph import get_cuda_graph_stats
    graph = {}
    for name, owner in (("hubert", getattr(engine.rvc, "model", None)),
                        ("rmvpe", getattr(engine.rvc, "model_rmvpe", None)),
                        ("synth", getattr(engine.rvc, "net_g", None))):
        if owner is not None:
            try:
                graph[name] = get_cuda_graph_stats(owner)
            except Exception:
                pass
    rmvpe_obj = getattr(engine.rvc, "model_rmvpe", None)
    if rmvpe_obj is not None:
        for sub in ("model", "mel_extractor"):
            obj = getattr(rmvpe_obj, sub, None)
            if obj is not None:
                try:
                    graph["rmvpe_" + sub] = get_cuda_graph_stats(obj)
                except Exception:
                    pass
    res = {
        "ok": True,
        "blocks": total_blocks,
        "inputSamples": int(len(wav)),
        "outputSamples": int(len(out_all)),
        "samplerate": engine.samplerate,
        "modelSr": engine.model_sr,
        "blockMs": round(block * 1000.0 / engine.samplerate, 1),
        "loadSec": round(load_s, 2),
        "totalSec": round(total_s, 2),
        "rtf": round(total_s / max(len(wav) / float(engine.samplerate), 1e-6), 3),
        "avgMs": round(sum(times) / len(times), 2) if times else 0,
        "p50Ms": pct(0.5), "p95Ms": pct(0.95), "maxMs": pct(1.0),
        "outRms": float(np.sqrt(np.mean(np.square(out_all)))) if out_all.size else 0.0,
        "outPeak": float(np.max(np.abs(out_all))) if out_all.size else 0.0,
        "latency": engine.latency_info(),
        "graph": graph,
        "output": outp,
    }
    jprint(res)
    return 0


# ---------------------------------------------------------------------------
# 常驻实时 worker（JSON-lines）
# ---------------------------------------------------------------------------

class RealtimeWorker:
    def __init__(self):
        self.engine = RealtimeEngine()
        self.quit = False
        self.lock = threading.RLock()

    def _run_start(self, a, token):
        try:
            ok = self.engine.prepare(a, need_device=True, token=token)
            if not ok or token != self.engine.run_token:
                emit("status", state="cancelled", message="启动已取消")
                return
            with self.lock:
                if token != self.engine.run_token:
                    return
                self.engine.start_stream()
            emit("status", state="running", message="实时变声运行中", latency=self.engine.latency_info(),
                 samplerate=self.engine.samplerate, modelSr=self.engine.model_sr)
        except Exception as e:
            with self.lock:
                self.engine.stop_stream()
            msg = str(e)
            log("启动失败：\n" + traceback.format_exc())
            emit("error", message=msg)
            emit("status", state="stopped", message="启动失败：" + msg)

    def handle(self, cmd, a=None):
        a = a or {}
        if cmd == "start":
            with self.lock:
                self.engine.run_token += 1
                token = self.engine.run_token
                self.engine.stop_stream()
            t = threading.Thread(target=self._run_start, args=(a, token), daemon=True)
            t.start()
            return
        if cmd == "stop":
            with self.lock:
                self.engine.run_token += 1
                self.engine.stop_stream()
            emit("status", state="stopped", message="已停止")
            return
        if cmd == "set":
            try:
                self.engine.update_params(a)
                emit("status", state="params", message="参数已更新",
                     pitch=self.engine.pitch, formant=self.engine.formant,
                     indexRate=self.engine.index_rate, rmsMixRate=self.engine.rms_mix_rate,
                     threshold=self.engine.threshold, f0method=self.engine.f0method)
            except Exception as e:
                emit("error", message=str(e))
            return
        if cmd == "quit":
            with self.lock:
                self.engine.run_token += 1
                self.engine.stop_stream()
            self.quit = True
            return
        if cmd == "ping":
            emit("pong", ts=int(time.time()))
            return
        emit("error", message="未知命令：" + str(cmd))

    def loop(self):
        emit("ready", engine="rvc", pid=os.getpid(), f0Methods=f0_methods(), assets=assets_state())
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                emit("error", message="无效 JSON：" + str(e))
                continue
            cmd = obj.get("cmd") or obj.get("command") or ""
            self.handle(cmd, obj)
            if self.quit:
                break
        try:
            with self.lock:
                self.engine.stop_stream()
        except Exception:
            pass


def main():
    if len(sys.argv) < 2:
        print("usage: rvc_bridge.py list|devices|assets|infer|selftest|realtime [json]", file=sys.stderr)
        return 2
    cmd = sys.argv[1]
    raw = sys.argv[2] if len(sys.argv) > 2 else "{}"
    a = {}
    if raw:
        try:
            a = json.loads(raw)
        except Exception:
            a = {}
    try:
        ensure_workspace_links()
        if cmd == "list":
            return cmd_list(a)
        if cmd == "assets":
            return cmd_assets(a)
        if cmd == "devices":
            return cmd_devices(a)
        if cmd == "infer":
            return cmd_infer(a)
        if cmd == "selftest":
            return cmd_selftest(a)
        if cmd == "train_info":
            return cmd_train_info(a)
        if cmd == "train_preprocess":
            return cmd_train_preprocess(a)
        if cmd == "train_extract":
            return cmd_train_extract(a)
        if cmd == "train_model":
            return cmd_train_model(a)
        if cmd == "train_index":
            return cmd_train_index(a)
        if cmd == "train_all":
            return cmd_train_all(a)
        if cmd == "realtime":
            RealtimeWorker().loop()
            return 0
        raise RuntimeError("未知命令：" + cmd)
    except Exception as e:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        jprint({"ok": False, "error": str(e), "traceback": tb})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())