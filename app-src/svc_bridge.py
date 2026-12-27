#!/usr/bin/env python3
# SVC 功能桥：为 SwiftUI App 提供 推理/训练/小工具 后端，逻辑对齐 svc/app.py（macOS 路径改写）
import sys, os, json, glob, shutil, subprocess, datetime, zipfile
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.expanduser("~/SkyMS")
SVC = os.path.normpath(os.path.join(HERE, '..', 'engines', 'svc'))
os.chdir(SVC)

def ensure_workspace_links():
    """Keep training/input/output folders in the user's ~/SkyMS workspace portable."""
    ws = os.path.join(os.path.expanduser("~"), "SkyMS")
    targets = {
        "dataset_raw": os.path.join(ws, "input", "conversion", "dataset_raw"),
        "dataset": os.path.join(ws, "output", "conversion", "training", "dataset"),
        "filelists": os.path.join(ws, "output", "conversion", "training", "filelists"),
        "raw": os.path.join(ws, "input", "conversion", "raw"),
        "results": os.path.join(ws, "output", "conversion", "_infer_stage"),
        "models": os.path.join(ws, "resources", "models", "SVC", "models"),
        "pretrain": os.path.join(ws, "resources", "models", "SVC", "pretrain"),
    }
    for name, target in targets.items():
        os.makedirs(target if name in ("dataset_raw", "raw", "results", "models", "pretrain") else os.path.dirname(target), exist_ok=True)
        link = os.path.join(SVC, name)
        if os.path.islink(link):
            if os.path.realpath(link) != os.path.realpath(target):
                os.unlink(link); os.symlink(target, link)
        elif not os.path.exists(link):
            os.symlink(target, link)

ensure_workspace_links()
workdir = "logs/44k"; dataset_dir = "dataset/44k"; models_backup_path = os.path.join(WORKSPACE, "output", "conversion", "training", "models_backup")
diff_workdir = "logs/44k/diffusion"

def stream(cmd):
    print('$ ' + ' '.join(str(c) for c in cmd), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], cwd=SVC)
    return p.wait()

def run_many(cmds):
    for c in cmds:
        rc = stream(c)
        if rc != 0:
            return rc
    return 0

def check_dataset():
    if not os.listdir(dataset_dir):
        return "数据集不存在，请检查 dataset 文件夹"
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            if f.endswith('.npy') or f.endswith('.pt'):
                return None
    return "数据集中未检测到 f0 和 hubert 文件，可能是预处理未完成"

PRETRAIN = {
    "vec256l9": ("D_0.pth", "G_0.pth", "pre_trained_model"),
    "vec768l12": ("D_0.pth", "G_0.pth", "pre_trained_model/768l12"),
    "vec768l12_tiny": ("D_0.pth", "G_0.pth", "pre_trained_model/tiny/vec768l12_vol_emb"),
    "hubertsoft": ("D_0.pth", "G_0.pth", "pre_trained_model/hubertsoft"),
    "whisper-ppg": ("D_0.pth", "G_0.pth", "pre_trained_model/whisper-ppg"),
    "cnhubertlarge": ("D_0.pth", "G_0.pth", "pre_trained_model/cnhubertlarge"),
    "dphubert": ("D_0.pth", "G_0.pth", "pre_trained_model/dphubert"),
    "wavlmbase+": ("D_0.pth", "G_0.pth", "pre_trained_model/wavlmbase+"),
    "whisper-ppg-large": ("D_0.pth", "G_0.pth", "pre_trained_model/whisper-ppg-large"),
}
DIFF_PRETRAIN = {
    "768-kstepmax100": "pre_trained_model/diffusion/768l12/max100/model_0.pt",
    "vec768l12": "pre_trained_model/diffusion/768l12/model_0.pt",
    "hubertsoft": "pre_trained_model/diffusion/hubertsoft/model_0.pt",
    "whisper-ppg": "pre_trained_model/diffusion/whisper-ppg/model_0.pt",
}

def cmd_preprocess(a):
    # 清理旧 dataset 说话人目录
    for d in os.listdir(dataset_dir):
        p = os.path.join(dataset_dir, d)
        if os.path.isdir(p): shutil.rmtree(p); print('Deleting previous dataset:', d, flush=True)
    cmds = [[sys.executable, "resample.py"] + (["--skip_loudnorm"] if a.get("skip_loudnorm") else []),
            [sys.executable, "preprocess_flist_config.py", "--speech_encoder", a.get("encoder", "vec768l12")]
            + (["--vol_aug"] if a.get("vol_aug") else []) + (["--tiny"] if a.get("tiny_enable") else []),
            [sys.executable, "preprocess_hubert_f0.py", "--num_processes", str(a.get("num_processes", 4)),
             "--f0_predictor", a.get("f0_predictor", "rmvpe")] + (["--use_diff"] if a.get("use_diff") else [])]
    rc = run_many(cmds)
    if rc == 0:
        try:
            c = json.load(open("configs/config.json", encoding="utf-8")); print('说话人:', c.get('spk'))
        except Exception: pass
    return rc

def cmd_regen_config(a):
    return stream([sys.executable, "preprocess_flist_config.py", "--speech_encoder", a.get("encoder", "vec768l12")]
                  + (["--vol_aug"] if a.get("vol_aug") else []) + (["--tiny"] if a.get("tiny_enable") else []))

def cmd_write_config(a):
    import yaml
    cfg = json.load(open("configs/config.json", encoding="utf-8"))
    t = cfg['train']
    t['log_interval'] = int(a.get('log_interval', t.get('log_interval', 200)))
    t['eval_interval'] = int(a.get('eval_interval', t.get('eval_interval', 800)))
    t['keep_ckpts'] = int(a.get('keep_ckpts', t.get('keep_ckpts', 3)))
    t['batch_size'] = int(a.get('batch_size', t.get('batch_size', 6)))
    t['learning_rate'] = float(a.get('lr', t.get('learning_rate', 0.0001)))
    amp = a.get('amp_dtype', 'fp16')
    t['fp16_run'] = amp in ('fp16', 'bf16')
    t['half_type'] = amp if amp in ('fp16', 'bf16') else 'fp16'
    t['all_in_mem'] = bool(a.get('all_in_mem', False))
    json.dump(cfg, open("configs/config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    dc = yaml.safe_load(open("configs/diffusion.yaml", encoding="utf-8"))
    dt = dc['train']
    dt['num_workers'] = int(a.get('diff_num_workers', dt.get('num_workers', 4)))
    dt['cache_all_data'] = bool(a.get('diff_cache_all_data', dt.get('cache_all_data', False)))
    dt['batch_size'] = int(a.get('diff_batch_size', dt.get('batch_size', 24)))
    dt['lr'] = float(a.get('diff_lr', dt.get('lr', 0.0001)))
    dt['interval_log'] = int(a.get('diff_interval_log', dt.get('interval_log', 100)))
    dt['interval_val'] = int(a.get('diff_interval_val', dt.get('interval_val', 1000)))
    dt['cache_device'] = str(a.get('diff_cache_device', dt.get('cache_device', 'cpu')))
    dt['amp_dtype'] = str(a.get('diff_amp_dtype', dt.get('amp_dtype', 'fp32')))
    dt['interval_force_save'] = int(a.get('diff_force_save', dt.get('interval_force_save', 5000)))
    dc.setdefault('model', {})['k_step_max'] = 100 if a.get('diff_k_step_max', False) else 0
    yaml.safe_dump(dc, open("configs/diffusion.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    print('配置文件写入完成'); return 0

def cmd_train_sovits(a):
    warn = check_dataset()
    if warn: print(warn); return 3
    enc = 'vec768l12_tiny' if a.get('tiny_enable') else a.get('encoder', 'vec768l12')
    if enc not in PRETRAIN: print('未知编码器'); return 3
    continuing = bool(a.get('continue', False))
    if not continuing:
        d0, g0, base = PRETRAIN[enc]
        stamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M')
        backup = os.path.join(models_backup_path, stamp)
        if os.listdir(workdir) != ['diffusion']:
            os.makedirs(backup, exist_ok=True)
            for f in os.listdir(workdir):
                if f != 'diffusion':
                    shutil.move(os.path.join(workdir, f), os.path.join(backup, f))
        dp, gp = os.path.join(base, d0), os.path.join(base, g0)
        if os.path.isfile(dp) and os.path.isfile(gp):
            shutil.copy(dp, os.path.join(workdir, d0)); shutil.copy(gp, os.path.join(workdir, g0))
            print('已装载预训练模型:', enc, base, flush=True)
        else:
            print(enc, '的预训练模型不存在，未装载预训练模型', flush=True)
    else:
        if not [f for f in os.listdir(workdir) if f.startswith('G_') and f.endswith('.pth')]:
            print('你还没有已开始的训练'); return 3
    return stream([sys.executable, "train.py", "-c", "configs/config.json", "-m", "44k"])

def cmd_kmeans(a):
    if not os.listdir(dataset_dir): print('数据集不存在'); return 3
    return stream([sys.executable, "cluster/train_cluster.py"] + (["--gpu"] if a.get('gpu') else []))

def cmd_train_index(a):
    if not os.listdir(dataset_dir): print('数据集不存在'); return 3
    return stream([sys.executable, "train_index.py", "-c", "configs/config.json"])

def cmd_train_diff(a):
    if not os.listdir(dataset_dir): print('数据集不存在'); return 3
    continuing = bool(a.get('continue', False))
    enc = a.get('encoder', 'vec768l12')
    if not continuing:
        stamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M')
        backup = os.path.join(models_backup_path, 'diffusion', stamp)
        if len(os.listdir(diff_workdir)) != 0:
            os.makedirs(backup, exist_ok=True)
            for f in os.listdir(diff_workdir):
                shutil.move(os.path.join(diff_workdir, f), os.path.join(backup, f))
        key = '768-kstepmax100' if a.get('k_step_max') else enc
        if key not in DIFF_PRETRAIN: print('所选编码器不支持训练扩散模型'); return 3
        src = DIFF_PRETRAIN[key]
        if not os.path.isfile(src): print('缺少扩散底模:', src); return 3
        shutil.copy(src, os.path.join(diff_workdir, 'model_0.pt'))
        print('已加载扩散底模:', src, flush=True)
    else:
        if not [f for f in os.listdir(diff_workdir) if f.endswith('.pt')]:
            print('你还没有已开始的扩散训练'); return 3
    return stream([sys.executable, "train_diff.py", "-c", "configs/diffusion.yaml"])

def cmd_slice(a):
    from fap.utils.file import AUDIO_EXTENSIONS, list_files
    from fap.utils.slice_audio_v2 import slice_audio_file_v2
    inp, out = a.get('input',''), a.get('output','')
    if not out: print('请先选择输出文件夹'); return 3
    if os.path.abspath(inp) == os.path.abspath(out): print('输出目录不能和输入目录相同'); return 3
    os.makedirs(out, exist_ok=True)
    files = list_files(inp, extensions=AUDIO_EXTENSIONS, recursive=False)
    for i, f in enumerate(files):
        print(f'[{i+1}/{len(files)}] 切片 {f}', flush=True)
        slice_audio_file_v2(input_file=f, output_dir=out, min_duration=float(a.get('min_sec',2)),
                            max_duration=float(a.get('max_sec',15)), min_silence_duration=float(a.get('min_silence_duration',0.3)),
                            top_db=-40, hop_length=10, max_silence_kept=float(a.get('max_silence_kept',1.0)))
    print('切片完成，输出目录:', out); return 0

def cmd_tool(a):
    name = a.get('name')
    if name == 'list_files':
        mode = a.get('mode', 'both')
        def ls(dirs, exts):
            out = []
            for d in dirs:
                for ext in exts:
                    for x in glob.glob(os.path.join(d, '*' + ext)):
                        if not os.path.isfile(x): continue
                        b = os.path.basename(x)
                        if b.endswith('.pth') and b.startswith('D_'): continue
                        if b.startswith('D_') and b != 'G_0.pth': continue
                        out.append(x.replace('\\', '/'))
            return sorted(out)
        if mode == 'second':
            dirs = {'models': ls(['models'], ['.pth']),
                    'configs': ls(['models'], ['.json']),
                    'diffs': ls(['models/diffusion'], ['.pt']),
                    'diff_configs': ls(['models'], ['.yaml']),
                    'clusters': ls(['models'], ['.pt', '.pkl']),
                    'work_models': ls(['logs/44k'], ['.pth']),
                    'work_configs': ls(['configs', 'logs/44k'], ['.json'])}
        elif mode == 'work':
            dirs = {'models': ls(['logs/44k'], ['.pth']),
                    'configs': ls(['configs', 'logs/44k'], ['.json']),
                    'diffs': ls(['logs/44k/diffusion'], ['.pt']),
                    'diff_configs': ls(['configs'], ['.yaml']),
                    'clusters': ls(['logs/44k'], ['.pt', '.pkl']),
                    'work_models': ls(['logs/44k'], ['.pth']),
                    'work_configs': ls(['configs', 'logs/44k'], ['.json'])}
        else:
            # 默认混合模式：models 新目录与 logs/44k + configs 旧工作目录一起读取
            dirs = {'models': ls(['models', 'logs/44k'], ['.pth']),
                    'configs': ls(['models', 'configs', 'logs/44k'], ['.json']),
                    'diffs': ls(['models/diffusion', 'logs/44k/diffusion'], ['.pt']),
                    'diff_configs': ls(['models', 'configs', 'logs/44k'], ['.yaml']),
                    'clusters': ls(['models', 'logs/44k'], ['.pt', '.pkl']),
                    'work_models': ls(['logs/44k'], ['.pth']),
                    'work_configs': ls(['configs', 'logs/44k'], ['.json'])}
        try:
            dirs['vocoders'] = sorted(d for d in os.listdir('pretrain') if os.path.isdir(os.path.join('pretrain', d)) and os.path.isfile(os.path.join('pretrain', d, 'model')) and os.path.isfile(os.path.join('pretrain', d, 'config.json')))
        except Exception:
            dirs['vocoders'] = []
        if a.get('devices'):
            devs = [{'value': 'Auto', 'label': '自动选择'}]
            try:
                import torch
                if torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        props = torch.cuda.get_device_properties(i)
                        mem = round(props.total_memory / (1024 ** 3), 1)
                        devs.append({'value': f'cuda:{i}', 'label': f'CUDA:{i} {props.name}（{mem} GB）'})
            except Exception as e:
                print('设备枚举失败:', e)
            devs.append({'value': 'cpu', 'label': 'CPU'})
            dirs['devices'] = devs
        dirs['mode'] = mode
        print('@@JSON@@' + json.dumps(dirs, ensure_ascii=False)); return 0
    if name == 'identify':
        root = 'checkpoints'
        if not os.path.exists(root): print(f'未找到 {root} 文件夹'); return 0
        dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
        if not dirs: print(f'未在 {root} 文件夹中找到模型文件夹'); return 0
        valid = []
        for d in dirs:
            ps = glob.glob(f'{root}/{d}/*.pth'); js = glob.glob(f'{root}/{d}/*.json')
            if len(ps) != 1 or len(js) != 1:
                print(f'错误: {root}/{d} 中找到 {len(ps)} 个 .pth 和 {len(js)} 个 .json，应各只有一个'); return 0
            valid.append(d)
        print(f'成功识别了 {len(valid)} 个模型：{valid}'); return 0
    if name == 'onnx':
        from onnx_export import main as onnx_export
        root = 'checkpoints'
        if not os.path.exists(root): print('未找到 checkpoints 文件夹'); return 0
        for d in [x for x in os.listdir(root) if os.path.isdir(os.path.join(root, x))]:
            ps = glob.glob(f'{root}/{d}/*.pth'); js = glob.glob(f'{root}/{d}/*.json')
            if not ps or not js: print(d, '缺少 pth 或 json'); continue
            try:
                onnx_export(d, Path(js[0]).name, Path(ps[0]).name); print('成功转换', d, flush=True)
            except Exception as e:
                print('转换', d, '出错:', e, flush=True)
        return 0
    if name == 'compress':
        from compress_model import removeOptimizer
        m = a.get('model', '')
        cand = [m, os.path.join('models', os.path.basename(m)), os.path.join('logs/44k', os.path.basename(m))]
        path = next((x for x in cand if os.path.isfile(x)), None)
        if not path: print('找不到模型文件:', m); return 3
        stem, ext = os.path.splitext(path)
        out = stem + '_compressed' + ext
        removeOptimizer('configs/config.json', path, bool(a.get('fp16', False)), out)
        print('模型已成功被保存在:', out); return 0
    if name == 'mix':
        from utils import mix_model
        d = a.get('models', {})
        if not d: print('请至少添加一个模型文件'); return 3
        paths = list(d.keys()); rates = [float(v) for v in d.values()]
        mode = 0 if a.get('mode', '凸组合') == '凸组合' else 1
        try:
            out = mix_model(paths, rates, mode); print('成功，文件被保存在:', out, flush=True); return 0
        except Exception as e:
            print('融合失败:', e); return 3
    if name == 'pack_info':
        m = a.get('model', '')
        js = a.get('config', '') or ''
        if not js or not os.path.isfile(js):
            js = os.path.splitext(m)[0] + '.json'
            if not os.path.isfile(js):
                alt = os.path.join('models', os.path.basename(js))
                js = alt if os.path.isfile(alt) else ''
        if not js or not os.path.isfile(js):
            print('@@JSON@@' + json.dumps({'config': '', 'speakers': '', 'encoder': ''}, ensure_ascii=False)); return 0
        c = json.load(open(js, encoding='utf-8'))
        enc = ''
        try:
            enc = c.get('model', {}).get('speech_encoder', '') or ('vec256l9' if c.get('model', {}).get('ssl_dim') == 256 else 'vec768l12')
        except Exception:
            pass
        print('@@JSON@@' + json.dumps({'config': os.path.basename(js), 'speakers': ','.join(c.get('spk', {}).keys()), 'encoder': enc}, ensure_ascii=False)); return 0
    if name == 'release_pack':
        m = a.get('model', ''); cfg = a.get('config', ''); spk = a.get('speaker', '')
        if not m or not cfg or not spk: print('存在必选项为空'); return 3
        os.makedirs('release_packs', exist_ok=True)
        zp = f'release_packs/{spk.replace(",", "_")}_release.zip'
        files = []
        mp = m if os.path.isfile(m) else os.path.join('models', m)
        cp = cfg if os.path.isfile(cfg) else os.path.join('models', cfg)
        if not os.path.isfile(mp): print('找不到模型:', m); return 3
        if not os.path.isfile(cp): print('找不到配置:', cfg); return 3
        files.append((mp, f'models/{os.path.basename(mp)}'))
        files.append((cp, f'models/{os.path.splitext(os.path.basename(mp))[0]}.json'))
        if a.get('diff') and a.get('diff') != 'no_diff':
            dp = a['diff'] if os.path.isfile(a['diff']) else os.path.join('models', 'diffusion', a['diff'])
            if os.path.isfile(dp): files.append((dp, f'models/diffusion/{os.path.basename(dp)}'))
        if a.get('cluster') and a.get('cluster') != 'no_cluster':
            cl = a['cluster'] if os.path.isfile(a['cluster']) else os.path.join('models', a['cluster'])
            if os.path.isfile(cl): files.append((cl, f'models/{os.path.basename(cl)}'))
        install_txt = f'release_packs/install_{spk.replace(",", "_")}.txt'
        open(install_txt, 'w').write(str(files) + '#' + spk)
        files.append((install_txt, 'install.txt'))
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
            for fp, target in files: z.write(fp, arcname=target)
        os.remove(install_txt)
        print('打包成功，请在 release_packs 目录查看:', zp); return 0
    if name == 'release_install':
        import ast
        zp = a.get('zip', '')
        if not os.path.isfile(zp): print('找不到安装包:', zp); return 3
        with zipfile.ZipFile(zp) as z: z.extractall('release_packs')
        txt = next((os.path.join('release_packs', f) for f in os.listdir('release_packs') if f.endswith('.txt')), None)
        if not txt: print('非格式化安装包，无法安装'); return 3
        content = open(txt).read(); fl, spk = content.split('#', 1)
        for _, target in ast.literal_eval(fl):
            if target and target != 'install.txt':
                src = os.path.join('release_packs', target); os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.move(src, target)
        shutil.rmtree('release_packs', ignore_errors=True); os.makedirs('release_packs', exist_ok=True)
        print('安装成功，可用说话人:', spk); return 0
    if name == 'tts':
        import base64, requests
        from sami import SAMIService
        ak, sk, appkey = a.get('ak',''), a.get('sk',''), a.get('appkey','')
        if not ak or not sk or not appkey: print('密钥和 APP_KEY 不能为空'); return 3
        if a.get('proxy'): os.environ['HTTP_PROXY'] = f"http://127.0.0.1:{int(a.get('port',7890))}/"
        svc = SAMIService(); svc.set_ak(ak); svc.set_sk(sk)
        resp = svc.common_json_handler('GetToken', {'appkey': appkey, 'token_version': 'volc-auth-v1', 'expiration': 3600})
        token = resp['token']
        data = base64.b64encode(open(a['audio'], 'rb').read()).decode()
        r = requests.post('https://sami.bytedance.com/api/v1/invoke', json={'appkey': appkey, 'token': token, 'namespace': 'MusicSourceSeparate', 'payload': json.dumps({'model': a.get('model','bs_4track_vocal')}), 'data': data})
        j = r.json()
        print('task_id=', j.get('task_id'), 'status=', j.get('status_code'), j.get('status_text'))
        if j.get('data'):
            out_p = os.path.join(WORKSPACE, 'output', 'conversion', 'tts_output.wav'); os.makedirs(os.path.dirname(out_p), exist_ok=True)
            open(out_p,'wb').write(base64.b64decode(j['data']))
            print('@@JSON@@' + json.dumps({'path': out_p, 'msg': 'Success'})); return 0
        print('@@JSON@@' + json.dumps({'path': '', 'msg': '失败'})); return 3
    print('unknown tool'); return 2

def cmd_infer(a):
    # 单条/批量推理：复制到 raw/ 后用 inference_main.py 统一跑，再把结果复制到目标目录
    inputs = a.get('inputs', [])
    names = []
    for f in inputs:
        src = Path(f)
        dst = Path('raw') / src.name
        os.makedirs('raw', exist_ok=True)
        try:
            same_file = dst.exists() and os.path.samefile(src, dst)
        except OSError:
            same_file = False
        if not same_file:
            shutil.copyfile(src, dst)
        names.append(src.name)
    if not names: print('没有输入文件'); return 3
    def num(*keys, default=0):
        for k in keys:
            if k in a and a[k] not in (None, ''):
                try: return float(a[k])
                except Exception: pass
        return default
    k_step = num('k_step', default=100)
    if a.get('shallow') and k_step < 1: k_step = 100
    fmt = a.get('fmt') or a.get('format') or 'wav'
    ns = num('noise_scale', 'noise', 'noice_scale', default=0.4)
    pad = num('pad_seconds', 'pad', default=0.5)
    lg = num('lg', default=1.0)
    lgr = num('lgr', default=0.75)
    cr = num('cluster_ratio', 'cr', default=0.0)
    try:
        sd = int(float(a.get('slice_db', -50)))
    except Exception:
        sd = -50
    clip = num('clip', 'cl_num', default=0)
    eak = int(num('eak', default=0))
    lea = num('lea', 'loudness_envelope_adjustment', default=0)
    ft = num('cr_threshold', 'ft', default=0.05)
    args = [sys.executable, "inference_main.py", "-m", a.get('model','models/xixi_11600.pth'),
            "-c", a.get('config','models/xixi_11600.json'), "-n", *names,
            "-s", a.get('spk','xixi'), "-t", str(a.get('trans',0)),
            "-f0p", a.get('f0p','rmvpe'), "-dm", a.get('diff_model','models/diffusion/xixi_model_2000.pt'),
            "-dc", a.get('diff_config','models/xixi_model_2000.yaml'), "-ks", str(int(k_step)),
            "-lea", str(lea), "-wf", fmt,
            "-sd", str(sd), "-ns", str(ns),
            "-p", str(pad), "-cl", str(clip),
            "-lg", str(lg), "-lgr", str(lgr),
            "-cr", str(cr), "-eak", str(eak),
            "-ft", str(ft)]
    if a.get('shallow'): args.append('-shd')
    if a.get('only_diff'): args.append('-od')
    if a.get('enhance'): args.append('-eh')
    if a.get('auto_f0'): args.append('-a')
    if a.get('second_encoding') or a.get('second_encode'): args.append('-se')
    if a.get('feature_retrieval'): args.append('-fr')
    cm = a.get('cluster_model') or a.get('cluster')
    if cm: args += ['-cm', cm]
    dev = a.get('device') or ''
    if dev and str(dev).lower() != 'auto': args += ['-d', str(dev)]
    print('@@PROGRESS@@5|加载模型并推理', flush=True)
    rc = stream(args)
    if rc != 0: return rc
    print('@@PROGRESS@@96|复制输出文件', flush=True)
    trans = int(a.get('trans', 0)); spk = a.get('spk','xixi'); f0p = a.get('f0p','rmvpe')
    kind = 'sovdiff' if a.get('shallow') else ('diff' if a.get('only_diff') else 'sovits')
    key = 'auto' if a.get('auto_f0') else f'{trans}key'
    outdir = a.get('output_dir') or os.path.join(WORKSPACE, 'output', 'conversion')
    os.makedirs(outdir, exist_ok=True)
    outs = []
    for n in names:
        p = f"results/{n}_{key}_{spk}_{kind}_{f0p}.{fmt}"
        if os.path.isfile(p):
            dst = os.path.join(outdir, os.path.basename(p))
            if os.path.abspath(dst) != os.path.abspath(p):
                shutil.copyfile(p, dst)
            outs.append(dst)
        else:
            print('未找到结果文件:', p)
    print('@@PROGRESS@@100|转换完成', flush=True)
    print('@@JSON@@' + json.dumps({'outputs': outs}, ensure_ascii=False))
    return 0

CMDS = {'preprocess': cmd_preprocess, 'regen_config': cmd_regen_config, 'write_config': cmd_write_config,
        'train_sovits': cmd_train_sovits, 'kmeans': cmd_kmeans, 'train_index': cmd_train_index,
        'train_diff': cmd_train_diff, 'slice': cmd_slice, 'tool': cmd_tool, 'infer': cmd_infer}

def main():
    if len(sys.argv) < 2: print('usage'); return 2
    cmd = sys.argv[1]
    args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    fn = CMDS.get(cmd)
    if not fn: print('unknown command', cmd); return 2
    return fn(args) or 0

if __name__ == '__main__':
    sys.exit(main())
