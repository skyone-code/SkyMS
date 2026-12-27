#!/usr/bin/env python3
# 一键翻唱：音频 -> MSST 多级分离 -> SVC 转换主 vocal -> 主 vocal + MSST 前两级非 vocal 混音成品
import sys, os, json, shutil, subprocess, tempfile, time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.expanduser("~/SkyMS")
MSST_PY = os.path.join(ROOT, 'SkyMS-Python')
SVC_BIN = os.path.join(ROOT, 'svc-macos')
MSST_BRIDGE = os.path.join(ROOT, 'app-src', 'msst_bridge.py')
SVC_BRIDGE = os.path.join(ROOT, 'app-src', 'svc_bridge.py')

STAGE_DIRS = [('vocal', 'separation_results'), ('kara', 'karaoke_results'), ('reverb', 'deverb_results'), ('other', 'other_results')]
AUDIO_EXTS = ('.wav', '.flac', '.mp3', '.m4a', '.aac', '.ogg')

def run(cmd, prog_base=0, prog_end=100, env=None):
    print('>>>', ' '.join(cmd[:3]), '...', flush=True)
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors='replace', bufsize=1, env=env)
    for line in p.stdout:
        if line.startswith('@@PROGRESS@@'):
            try:
                rest = line[len('@@PROGRESS@@'):].strip()
                pct_s, label = rest.split('|', 1)
                pct = float(pct_s)
                mapped = prog_base + (prog_end - prog_base) * pct / 100.0
                print(f'@@PROGRESS@@{int(mapped)}|{label}', flush=True)
            except Exception:
                pass
            continue
        if line.startswith('@@RANGE@@'):
            continue
        print(line, end='', flush=True)
    return p.wait()

def find_audio_recursive(path):
    found = []
    if not os.path.isdir(path):
        return found
    for base, _, files in os.walk(path):
        for f in sorted(files):
            if f.lower().endswith(AUDIO_EXTS):
                found.append(os.path.join(base, f))
    return sorted(found)

def pick_main_vocal(stage_dir):
    if not os.path.isdir(stage_dir):
        return None
    files = [os.path.join(stage_dir, f) for f in sorted(os.listdir(stage_dir))
             if os.path.isfile(os.path.join(stage_dir, f)) and f.lower().endswith(AUDIO_EXTS)]
    return files[0] if files else None

def append_to_mix(mix, data):
    import numpy as np
    if data.shape[1] != mix.shape[1]:
        if data.shape[1] == 1 and mix.shape[1] > 1:
            data = np.repeat(data, mix.shape[1], axis=1)
        elif mix.shape[1] == 1 and data.shape[1] > 1:
            mix = np.repeat(mix, data.shape[1], axis=1)
        else:
            ch = min(mix.shape[1], data.shape[1])
            mix = mix[:, :ch]; data = data[:, :ch]
    n = max(mix.shape[0], data.shape[0])
    if mix.shape[0] < n:
        mix = np.pad(mix, ((0, n - mix.shape[0]), (0, 0)))
    if data.shape[0] < n:
        data = np.pad(data, ((0, n - data.shape[0]), (0, 0)))
    return mix + data

def mix_final(vocal_path, other_paths, out_path):
    import numpy as np
    import soundfile as sf
    import librosa
    mix, sr = sf.read(vocal_path, always_2d=True, dtype='float32')
    for p in other_paths:
        data, sr2 = sf.read(p, always_2d=True, dtype='float32')
        if sr2 != sr:
            data = librosa.resample(data.T, orig_sr=sr2, target_sr=sr).T.astype(np.float32)
        mix = append_to_mix(mix, data)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.999:
        mix = mix * (0.999 / peak)
    sf.write(out_path, mix, sr, subtype='PCM_16')
    return out_path

HISTORY_FILE = os.path.join(WORKSPACE, 'output', 'conversion', 'pipeline', 'history.json')

def append_history(record):
    try:
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        items = []
        if os.path.isfile(HISTORY_FILE):
            with open(HISTORY_FILE, encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list):
                items = data
        items.insert(0, record)
        items = items[:100]
        tmp_path = HISTORY_FILE + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, HISTORY_FILE)
    except Exception as e:
        print('写入翻唱记录失败:', e, flush=True)

def main():
    a = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    audio = a.get('audio', '')
    if not audio or not os.path.isfile(audio):
        print('请选择有效的音频文件'); return 2
    print('@@PROGRESS@@2|准备翻唱', flush=True)
    out_dir = os.path.expanduser(a.get('output_dir') or os.path.join(WORKSPACE, 'output', 'conversion', 'pipeline'))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(audio))[0]
    tmp = tempfile.mkdtemp(prefix='msst_svc_pipe_')
    src_copy = os.path.join(tmp, os.path.basename(audio))
    shutil.copy(audio, src_copy)

    stages = a.get('stages') or {}
    if not stages and a.get('msst_model'):
        stages = {'vocal': a.get('msst_model')}
    stages = {k: v for k, v in stages.items() if v}
    if not stages:
        print('请至少选择一级 MSST 模型'); return 3
    active = [(k, sub) for k, sub in STAGE_DIRS if stages.get(k)]
    msst_json = {'input': src_copy, 'stages': stages,
                 'fast': False, 'tta': False,
                 'cpu': bool(a.get('cpu', False)), 'store_root': os.path.join(tmp, 'msst_out')}
    print('@@PROGRESS@@5|MSST 人声分离', flush=True)
    msst_env = os.environ.copy()
    msst_env.pop('PYTHONPATH', None)
    rc = run([MSST_PY, MSST_BRIDGE, 'run', json.dumps(msst_json, ensure_ascii=False)], 5, 45, env=msst_env)
    if rc != 0:
        print('MSST 分离失败'); return rc

    print('@@PROGRESS@@46|整理分离结果与伴奏', flush=True)
    store_root = os.path.join(tmp, 'msst_out')
    last_stage_dir = os.path.join(store_root, active[-1][1])
    vocal = pick_main_vocal(last_stage_dir)
    if not vocal:
        print('未找到最后一级分离出的 vocal 文件:', last_stage_dir); return 4

    # 前两级的非 vocal 轨道（第一级伴奏 + 第二级分离出的非 vocal）
    non_vocals = []
    for idx, (k, sub) in enumerate(active):
        if idx >= 2:
            break
        inst_files = find_audio_recursive(os.path.join(store_root, sub, 'instrumental'))
        if inst_files:
            non_vocals.append(inst_files[0])
    print('最终 vocal:', os.path.basename(vocal), flush=True)
    for p in non_vocals:
        print('非 vocal 轨道:', os.path.basename(p), flush=True)

    raw_dir = os.path.join(tmp, 'raw'); os.makedirs(raw_dir, exist_ok=True)
    clean_name = f'{stem}_pipe'
    svc_input = os.path.join(raw_dir, clean_name + '.wav')
    shutil.copy(vocal, svc_input)
    svc_model = a.get('svc_model', 'models/xixi_11600.pth')
    svc_config = a.get('svc_config', 'models/xixi_11600.json')
    spk = str(a.get('spk') or '').strip()
    speakers = []
    try:
        with open(svc_config, encoding='utf-8') as f:
            cfg_data = json.load(f)
        speakers = list((cfg_data.get('spk') or {}).keys())
    except Exception:
        pass
    if not spk or (speakers and spk not in speakers):
        spk = speakers[0] if speakers else (spk or 'xixi')
    use_diff = bool(a.get('diff_model')) and bool(a.get('diff_config'))
    svc_json = {'inputs': [svc_input], 'model': svc_model,
                'config': svc_config, 'spk': spk,
                'trans': int(a.get('trans', 0)), 'f0p': a.get('f0p', 'rmvpe'), 'auto_f0': True,
                'k_step': a.get('k_step', '100'), 'format': 'wav', 'output_dir': os.path.join(tmp, 'svc_out'),
                'enhance': False, 'shallow': bool(a.get('shallow', True)) and use_diff, 'only_diff': False,
                'feature_retrieval': False}
    if use_diff:
        svc_json['diff_model'] = a['diff_model']
        svc_json['diff_config'] = a['diff_config']
    print('@@PROGRESS@@50|SVC 歌声转换', flush=True)
    rc = run([SVC_BIN, SVC_BRIDGE, 'infer', json.dumps(svc_json, ensure_ascii=False)], 50, 95)
    if rc != 0:
        print('SVC 转换失败'); return rc

    print('@@PROGRESS@@97|合成成品与保存分轨', flush=True)
    svc_files = find_audio_recursive(os.path.join(tmp, 'svc_out'))
    if not svc_files:
        print('未找到 SVC 输出文件'); return 5
    converted = svc_files[0]
    ext = os.path.splitext(converted)[1].lower() or '.wav'

    stems_dir = os.path.join(out_dir, stem + '_stems')
    os.makedirs(stems_dir, exist_ok=True)
    vocal_stem = os.path.join(stems_dir, stem + '_vocal_converted' + ext)
    shutil.copy(converted, vocal_stem)
    stem_paths = []
    for i, p in enumerate(non_vocals):
        label = 'msst1_nonvocal' if i == 0 else ('msst2_nonvocal' if i == 1 else f'msst{i+1}_nonvocal')
        dst = os.path.join(stems_dir, stem + '_' + label + os.path.splitext(p)[1].lower())
        shutil.copy(p, dst)
        stem_paths.append(dst)

    final_path = os.path.join(out_dir, stem + '_cover' + ext)
    mix_final(vocal_stem, stem_paths, final_path)
    outs = [final_path, vocal_stem] + stem_paths
    shutil.rmtree(tmp, ignore_errors=True)
    history_items = [{'label': '成品混音', 'path': final_path},
                     {'label': '转换后主唱', 'path': vocal_stem}]
    for i, p in enumerate(stem_paths):
        history_items.append({'label': f'MSST{i + 1} 非人声', 'path': p})
    record = {
        'version': 1,
        'id': str(int(time.time() * 1000)),
        'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'input': audio,
        'input_name': os.path.basename(audio),
        'output_dir': out_dir,
        'msst_stages': stages,
        'msst_models': [os.path.basename(stages[k]) for k, _ in active if stages.get(k)],
        'svc_model': svc_json['model'],
        'svc_config': svc_json['config'],
        'diff_model': svc_json.get('diff_model', ''),
        'diff_config': svc_json.get('diff_config', ''),
        'spk': svc_json['spk'],
        'trans': svc_json['trans'],
        'k_step': svc_json['k_step'],
        'shallow': bool(svc_json.get('shallow', False)),
        'cover': final_path,
        'vocal': vocal_stem,
        'stems': stem_paths,
        'outputs': outs,
        'items': history_items,
    }
    append_history(record)
    print('@@PROGRESS@@100|翻唱完成', flush=True)
    print('@@JSON@@' + json.dumps({'outputs': outs}, ensure_ascii=False))
    print('翻唱完成，成品:', final_path, flush=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())