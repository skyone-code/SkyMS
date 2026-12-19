import platform, os
try:
    import ffmpeg
except Exception:
    ffmpeg = None
import numpy as np
import av
from io import BytesIO


def wav2(i, o, format):
    inp = av.open(i, "r")
    if format == "m4a":
        format = "mp4"
    out = av.open(o, "w", format=format)
    if format == "ogg":
        format = "libvorbis"
    if format == "mp4":
        format = "aac"

    ostream = out.add_stream(format)

    for frame in inp.decode(audio=0):
        for p in ostream.encode(frame):
            out.mux(p)

    for p in ostream.encode(None):
        out.mux(p)

    out.close()
    inp.close()


def load_audio(file, sr):
    """macOS 本地优先用 PyAV / soundfile 解码重采样，不依赖外部 ffmpeg 可执行文件。"""
    import os as _os
    file = clean_path(file)
    try:
        import av
        import numpy as np
        container = av.open(file)
        try:
            if not container.streams.audio:
                raise RuntimeError("no audio stream")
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
            if chunks:
                return np.concatenate(chunks).astype(np.float32, copy=False)
        finally:
            container.close()
    except Exception:
        pass
    try:
        import soundfile as sf
        import numpy as np
        data, orig_sr = sf.read(file, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if int(orig_sr) != int(sr):
            try:
                import soxr
                mono = soxr.resample(mono, int(orig_sr), int(sr), quality="VHQ")
            except Exception:
                import librosa
                mono = librosa.resample(mono, orig_sr=int(orig_sr), target_sr=int(sr))
        return np.asarray(mono, dtype=np.float32)
    except Exception:
        pass
    if ffmpeg is None:
        raise RuntimeError(f"Failed to load audio: ffmpeg module unavailable")
    try:
        out, _ = (
            ffmpeg.input(file, threads=0)
            .output("-", format="f32le", acodec="pcm_f32le", ac=1, ar=sr)
            .run(cmd=["ffmpeg", "-nostdin"], capture_stdout=True, capture_stderr=True)
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load audio: {e}")
    return np.frombuffer(out, np.float32).flatten()


def clean_path(path_str):
    if platform.system() == "Windows":
        path_str = path_str.replace("/", "\\")
    return path_str.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
