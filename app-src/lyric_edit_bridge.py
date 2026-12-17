#!/usr/bin/env python3
"""YingMusic-Singer-Plus lyric-edit bridge for the Sky MS app.

Contract with Swift:
  @@PROGRESS@@<percent>|<label>
  @@JSON@@{...}
"""
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

ENGINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engines", "lyric_edit"))
WORKSPACE = os.path.expanduser("~/SkyMS")
MODEL_DIR = os.environ.get("SKYMS_LYRIC_MODEL_DIR", os.path.join(WORKSPACE, "resources", "models", "LyricEdit", "model"))
DEFAULT_OUT = os.path.join(WORKSPACE, "output", "conversion", "lyric_edit")

if ENGINE not in sys.path:
    sys.path.insert(0, ENGINE)


def emit_progress(pct, label):
    print(f"@@PROGRESS@@{max(0.0, min(100.0, float(pct))):.1f}|{label}", flush=True)


def emit_json(obj):
    print("@@JSON@@" + json.dumps(obj, ensure_ascii=False), flush=True)


def ensure_model_files():
    g2p_sources = os.path.join(
        ENGINE, "src", "YingMusicSinger", "utils", "f5_tts", "g2p", "sources"
    )
    needed = [
        os.path.join(MODEL_DIR, "config.json"),
        os.path.join(MODEL_DIR, "model.safetensors"),
        os.path.join(MODEL_DIR, "ckpts", "MelBandRoformer.ckpt"),
        os.path.join(MODEL_DIR, "ckpts", "config_vocals_mel_band_roformer_kj.yaml"),
        os.path.join(g2p_sources, "g2p_chinese_model", "poly_bert_model.onnx"),
        os.path.join(g2p_sources, "chinese_lexicon.txt"),
    ]
    missing = [os.path.relpath(p, os.path.dirname(ENGINE)) for p in needed if not os.path.isfile(p)]
    if missing:
        raise RuntimeError("改词模型未安装或文件不完整：" + "、".join(missing) + "；请到 模型管理 → 改词模型 下载或导入")


def _safe_stem(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.strip() or "lyric_edit"


def normalize_lyrics(text):
    text = (text or "").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in re.split(r"[\n|]+", text) if ln.strip()]
    return lines


def lyric_units(text):
    """Word/character units, keeping English words whole and dropping separators/punctuation."""
    text = text or ""
    # Chinese chars individually; latin words/numbers as one unit; punctuation kept as unit for rhythm hints
    return re.findall(r"[A-Za-z][A-Za-z'\-]*|[0-9]+|[\u3400-\u9fff]|[，。！？、；：,.!?;:]", text)


def slice_units(units, start_frac, end_frac):
    n = len(units)
    if n == 0:
        return []
    a = int(math.floor(start_frac * n + 1e-9))
    b = int(math.ceil(end_frac * n - 1e-9))
    a = max(0, min(n, a))
    b = max(a, min(n, b))
    return units[a:b]


def units_to_text(units):
    if not units:
        return ""
    out = []
    for i, u in enumerate(units):
        if i == 0:
            out.append(u)
        elif re.match(r"^[A-Za-z0-9']", u) and re.match(r"^[A-Za-z0-9']", units[i - 1]):
            out.append(" " + u)
        else:
            out.append(u)
    s = "".join(out).strip(" ，。！？、；：,.!?;:")
    return s


def find_chunk_bounds(wav_mono, sr, chunk_sec, min_chunk_sec=5.0):
    """Cut near low-energy points so phrase boundaries are less likely to be split."""
    total = wav_mono.shape[-1]
    if total <= int(chunk_sec * sr):
        return [(0, total)]
    step = max(1, int(0.1 * sr))
    rms = []
    for i in range(0, total, step):
        seg = wav_mono[i:i + step].float()
        rms.append(float((seg * seg).mean().sqrt()) if seg.numel() else 0.0)
    bounds = []
    start = 0
    total_sec = total / sr
    while total_sec - start / sr > chunk_sec * 1.35:
        target = start + int(chunk_sec * sr)
        lo = max(start + int(min_chunk_sec * sr), target - int(1.8 * sr))
        hi = min(total, target + int(0.8 * sr))
        i0 = max(0, lo // step)
        i1 = min(len(rms), max(i0 + 1, hi // step + 1))
        best = min(range(i0, i1), key=lambda k: rms[k]) if i1 > i0 else i0
        cut = min(total, max(lo, best * step))
        bounds.append((start, cut))
        start = cut
    if start < total:
        bounds.append((start, total))
    return bounds


def separate_vocals(input_path, workdir):
    import torch
    import torch.distributed as dist
    import torchaudio
    # macOS custom PyTorch build has USE_DISTRIBUTED=0; inference only needs these harmless defaults.
    if not hasattr(dist, "is_initialized"):
        dist.is_initialized = lambda: False
    if not hasattr(dist, "get_world_size"):
        dist.get_world_size = lambda: 1
    if not hasattr(dist, "get_rank"):
        dist.get_rank = lambda: 0
    from src.third_party.MusicSourceSeparationTraining.inference_api import Separator

    cfg = os.path.join(MODEL_DIR, "ckpts", "config_vocals_mel_band_roformer_kj.yaml")
    ckpt = os.path.join(MODEL_DIR, "ckpts", "MelBandRoformer.ckpt")
    if not os.path.isfile(cfg) or not os.path.isfile(ckpt):
        raise RuntimeError("伴奏分离权重缺失，请重新下载 LyricEdit 模型")
    emit_progress(8, "分离人声与伴奏…")
    sep = Separator(config_path=cfg, checkpoint_path=ckpt, device="cuda:0" if torch.cuda.is_available() else "cpu")
    wav, sr = torchaudio.load(input_path)
    vocal_wav, inst_wav, out_sr = sep.separate(wav, sr)
    vocals_path = os.path.join(workdir, "vocals.wav")
    accomp_path = os.path.join(workdir, "accompaniment.wav")
    torchaudio.save(vocals_path, torch.from_numpy(vocal_wav), out_sr)
    torchaudio.save(accomp_path, torch.from_numpy(inst_wav), out_sr)
    del sep, wav
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    emit_progress(22, "人声分离完成")
    return vocals_path, accomp_path


def _run_separator_child(cmd, env, label):
    """运行 MSST / PyMSS 子进程并转发进度日志。"""
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
    except Exception as exc:
        raise RuntimeError(f"无法启动 {label}：{exc}")
    tail = []
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if line.startswith("@@PROGRESS@@"):
            body = line[len("@@PROGRESS@@"):]
            try:
                p_s, lbl = body.split("|", 1)
                frac = max(0.0, min(1.0, float(p_s) / 100.0))
                emit_progress(8 + 13.0 * frac, f"{label} · {lbl}")
            except Exception:
                pass
        elif line.startswith("@@RANGE@@") or line.startswith("@@JSON@@"):
            continue
        elif line.strip():
            print(line, flush=True)
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        detail = tail[-1] if tail else f"退出码 {rc}"
        raise RuntimeError(f"{label}失败：{detail}")


def external_separate(engine_name, input_path, sep_model, workdir):
    """调用 App 自带的 MSST / PyMSS 包装器做单级人声分离，返回 (vocals, accompaniment)。"""
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    env = os.environ.copy()
    # 清掉 lyric-edit venv 的 PYTHONPATH，避免污染 MSST / PyMSS 自己的依赖环境
    for key in ("PYTHONPATH", "PHONEMIZER_ESPEAK_LIBRARY", "PHONEMIZER_ESPEAK_DATA_PATH", "HF_HOME"):
        env.pop(key, None)
    env["PYTHONUNBUFFERED"] = "1"
    label = "MSST 分离" if engine_name == "msst" else "PyMSS 分离"
    if engine_name == "msst":
        wrapper = os.path.join(root, "SkyMS-Python")
        bridge = os.path.join(root, "app-src", "msst_bridge.py")
        store = os.path.join(workdir, "msst_sep")
        out_dir = os.path.join(store, "separation_results")
        payload = {
            "input": input_path,
            "stages": {"vocal": sep_model},
            "fast": False,
            "tta": False,
            "cpu": False,
            "store_root": store,
        }
    else:
        wrapper = os.path.join(root, "svc-macos")
        bridge = os.path.join(root, "app-src", "pymss_bridge.py")
        out_dir = os.path.join(workdir, "pymss_sep")
        payload = {
            "input": input_path,
            "model": sep_model,
            "output_dir": out_dir,
            "fast": False,
            "tta": False,
            "device": "auto",
        }
    if not os.path.isfile(wrapper):
        raise RuntimeError(f"未找到 {label} 运行包装器：{wrapper}")
    if not sep_model:
        raise RuntimeError(f"未选择 {label} 模型")
    emit_progress(8, f"{label}中…")
    cmd = [wrapper, bridge, "run", json.dumps(payload, ensure_ascii=False)]
    _run_separator_child(cmd, env, label)

    wavs = []
    if os.path.isdir(out_dir):
        for r, _dirs, names in os.walk(out_dir):
            for n in names:
                if n.lower().endswith(".wav"):
                    wavs.append(os.path.join(r, n))
    vocals = [p for p in wavs if "vocal" in os.path.basename(p).lower() and "instrumental" not in os.path.basename(p).lower()]
    accomp = [p for p in wavs if "instrumental" in os.path.basename(p).lower() or "accomp" in os.path.basename(p).lower()]
    if not accomp:
        # PyMSS 对单目标人声模型会把剩余伴奏命名为 *_other.wav
        accomp = [p for p in wavs if p not in vocals and (
            os.path.basename(p).lower() == "other.wav" or os.path.basename(p).lower().endswith("_other.wav")
        )]
    if not vocals:
        raise RuntimeError(f"{label}没有产出人声文件，请检查模型与输入音频")
    vocal_src = max(vocals, key=os.path.getsize)
    accomp_src = max(accomp, key=os.path.getsize) if accomp else ""
    vocal_out = os.path.join(workdir, "vocals.wav")
    shutil.copyfile(vocal_src, vocal_out)
    accomp_out = ""
    if accomp_src and os.path.isfile(accomp_src):
        accomp_out = os.path.join(workdir, "accompaniment.wav")
        shutil.copyfile(accomp_src, accomp_out)
    emit_progress(22, f"{label}完成")
    return vocal_out, accomp_out


def mix_vocal_and_accompaniment(vocal_path, accomp_path, out_path, vocal_gain=1.0):
    import torch
    import torchaudio

    vocal_wav, vocal_sr = torchaudio.load(vocal_path)
    accomp_wav, accomp_sr = torchaudio.load(accomp_path)
    if accomp_sr != vocal_sr:
        accomp_wav = torchaudio.functional.resample(accomp_wav, accomp_sr, vocal_sr)
    if vocal_wav.shape[0] != accomp_wav.shape[0]:
        if vocal_wav.shape[0] == 1:
            vocal_wav = vocal_wav.expand(accomp_wav.shape[0], -1)
        else:
            accomp_wav = accomp_wav.expand(vocal_wav.shape[0], -1)
    n = min(vocal_wav.shape[1], accomp_wav.shape[1])
    mixed = vocal_wav[:, :n] * float(vocal_gain) + accomp_wav[:, :n]
    peak = mixed.abs().max()
    if float(peak) > 1.0:
        mixed = mixed / peak
    torchaudio.save(out_path, mixed, sample_rate=vocal_sr)


def cmd_check(_o):
    ensure_model_files()
    import torch
    info = {
        "ok": True,
        "model_dir": MODEL_DIR,
        "cuda": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    emit_json(info)


def cmd_run(o):
    import torch
    import torchaudio
    from src.YingMusicSinger.infer.YingMusicSinger import YingMusicSinger

    ensure_model_files()
    input_path = (o.get("input") or "").strip()
    vocal_path = (o.get("vocal_path") or "").strip()
    accomp_path = (o.get("accompaniment_path") or "").strip()
    sep_engine = (o.get("separation_engine") or ("existing" if vocal_path and not input_path else "builtin")).lower()
    if sep_engine == "existing":
        if not vocal_path:
            raise RuntimeError("请选择已分离好的人声文件")
        if not os.path.isfile(vocal_path):
            raise RuntimeError(f"人声文件不存在：{vocal_path}")
        if accomp_path and not os.path.isfile(accomp_path):
            raise RuntimeError(f"伴奏文件不存在：{accomp_path}")
    else:
        if sep_engine not in ("builtin", "msst", "pymss"):
            raise RuntimeError(f"未知的分离方式：{sep_engine}")
        if not input_path:
            raise RuntimeError("缺少输入歌曲路径")
        if not os.path.isfile(input_path):
            raise RuntimeError(f"输入文件不存在：{input_path}")

    ref_text = (o.get("ref_text") or "").strip()
    target_text = (o.get("target_text") or "").strip()
    if not ref_text:
        raise RuntimeError("缺少原歌词")
    if not target_text:
        raise RuntimeError("缺少修改后的歌词")

    out_dir = o.get("output_dir") or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="skyms-lyric-")
    t0 = time.time()
    try:
        if sep_engine == "existing":
            emit_progress(18, "使用已有分离结果")
        elif sep_engine == "builtin":
            if o.get("separate", True) is not False:
                vocal_path, accomp_path = separate_vocals(input_path, workdir)
            else:
                vocal_path, accomp_path = input_path, ""
        else:
            vocal_path, accomp_path = external_separate(
                sep_engine, input_path, (o.get("separation_model") or "").strip(), workdir
            )

        emit_progress(25, "加载改词模型…")
        model = YingMusicSinger.from_pretrained(MODEL_DIR)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        emit_progress(44, "模型加载完成，开始改词推理…")

        nfe = int(o.get("nfe_step", 16) or 16)
        cfg = float(o.get("cfg_strength", 3.0) or 3.0)
        seed = int(o.get("seed", -1))
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)
        lrc_mode = o.get("lrc_align_mode") or "sentence_level"
        sil_end = float(o.get("sil_len_to_end", 0.5) if o.get("sil_len_to_end") is not None else 0.5)
        t_shift = float(o.get("t_shift", 0.5) if o.get("t_shift") is not None else 0.5)
        chunk_sec = float(o.get("chunk_seconds", 16.0) or 16.0)
        if chunk_sec <= 0:
            chunk_sec = 16.0

        src_wav, src_sr = torchaudio.load(vocal_path)
        total_len = src_wav.shape[-1]
        total_sec = total_len / float(src_sr)
        mono = src_wav.mean(dim=0) if src_wav.shape[0] > 1 else src_wav[0]
        bounds = find_chunk_bounds(mono, src_sr, chunk_sec)
        ref_units = lyric_units(ref_text)
        target_units = lyric_units(target_text)
        out_chunks = []
        t_infer = time.time()
        ran = 0
        skipped = 0
        for ci, (a, b) in enumerate(bounds):
            frac_a = a / float(total_len)
            frac_b = b / float(total_len)
            chunk = src_wav[:, a:b]
            chunk_dur = chunk.shape[-1] / float(src_sr)
            seg_rms = float((chunk.float() * chunk.float()).mean().sqrt()) if chunk.numel() else 0.0
            ref_seg = units_to_text(slice_units(ref_units, frac_a, frac_b))
            tgt_seg = units_to_text(slice_units(target_units, frac_a, frac_b))
            # Keep the exact original timing for silent / lyric-less sections.
            if seg_rms < 0.0025 or not ref_seg or not tgt_seg:
                out_chunks.append(torch.zeros_like(chunk))
                skipped += 1
            else:
                p = os.path.join(workdir, f"chunk_{ci:03d}.wav")
                torchaudio.save(p, chunk, src_sr)
                audio, sr = model(
                    ref_audio_path=p,
                    melody_audio_path=p,
                    ref_text=ref_seg,
                    target_text=tgt_seg,
                    lrc_align_mode=lrc_mode,
                    sil_len_to_end=sil_end,
                    t_shift=t_shift,
                    nfe_step=nfe,
                    cfg_strength=cfg,
                    seed=(seed + ci) & 0x7fffffff,
                )
                if sr != src_sr:
                    audio = torchaudio.functional.resample(audio, sr, src_sr)
                if audio.shape[0] != chunk.shape[0]:
                    if audio.shape[0] == 1 and chunk.shape[0] == 2:
                        audio = audio.expand(2, -1)
                    elif chunk.shape[0] == 1 and audio.shape[0] == 2:
                        audio = audio.mean(dim=0, keepdim=True)
                n = chunk.shape[-1]
                if audio.shape[-1] >= n:
                    audio = audio[:, :n]
                else:
                    audio = torch.nn.functional.pad(audio, (0, n - audio.shape[-1]))
                out_chunks.append(audio.cpu())
                ran += 1
                del audio
            emit_progress(44 + 42.0 * (ci + 1) / max(1, len(bounds)), f"改词推理 {ci + 1}/{len(bounds)}")
            if torch.cuda.is_available() and (ci % 3 == 2):
                torch.cuda.empty_cache()

        infer_sec = time.time() - t_infer
        emit_progress(86, "改写演唱完成，正在写出结果…")
        final_wav = torch.cat(out_chunks, dim=1) if out_chunks else torch.zeros_like(src_wav)
        if final_wav.shape[-1] < total_len:
            final_wav = torch.nn.functional.pad(final_wav, (0, total_len - final_wav.shape[-1]))
        final_wav = final_wav[:, :total_len]

        stem = _safe_stem(input_path if input_path and os.path.isfile(input_path) else vocal_path)
        vocal_out = os.path.join(out_dir, f"{stem}_改词人声.wav")
        torchaudio.save(vocal_out, final_wav, sample_rate=src_sr)

        final_out = vocal_out
        if accomp_path and os.path.isfile(accomp_path):
            final_out = os.path.join(out_dir, f"{stem}_改词.wav")
            mix_vocal_and_accompaniment(vocal_out, accomp_path, final_out, float(o.get("vocal_gain", 1.0)))
        outputs = [p for p in [final_out, vocal_out] if p and os.path.isfile(p)]
        outputs = list(dict.fromkeys(outputs))
        total = time.time() - t0
        emit_progress(100, "完成")
        emit_json({
            "outputs": outputs,
            "output_dir": out_dir,
            "seed": seed,
            "duration": round(total_sec, 2),
            "chunks": len(bounds),
            "processed_chunks": ran,
            "skipped_chunks": skipped,
            "infer_seconds": round(infer_sec, 2),
            "total_seconds": round(total, 2),
            "device": device,
        })
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    if len(sys.argv) < 2:
        print("usage: lyric_edit_bridge.py run|check <json>", file=sys.stderr)
        sys.exit(2)
    cmd = sys.argv[1]
    raw = sys.argv[2] if len(sys.argv) > 2 else "{}"
    o = json.loads(raw) if raw.strip().startswith("{") else {}
    try:
        if cmd == "run":
            cmd_run(o)
        elif cmd == "check":
            cmd_check(o)
        else:
            raise RuntimeError("unknown command: " + cmd)
    except Exception as e:
        emit_json({"error": str(e)})
        print(f"错误：{e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
