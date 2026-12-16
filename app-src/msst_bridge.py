#!/usr/bin/env python3
# MSST 功能桥：给 SwiftUI App 调用，逻辑对齐 msst_gui_zh.py（四槽位串联/快速配置/TTA/CPU/归档）
import sys, os, json, subprocess, shutil, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
MSST = os.path.normpath(os.path.join(HERE, '..', 'engines', 'msst'))
WORKSPACE = os.path.expanduser('~/SkyMS')
os.chdir(MSST)
CFG = json.load(open('model_config_zh.json', encoding='utf-8'))
STAGE_DIRS = [('vocal', 'separation_results'), ('kara', 'karaoke_results'), ('reverb', 'deverb_results'), ('other', 'other_results')]

def get_main_track(model):
    mt = CFG.get('main_tracks', {}).get(model, 'vocals')
    if isinstance(mt, list): mt = mt[0] if mt else 'vocals'
    return mt or 'vocals'

def organize_stage(store_dir, main_track):
    """对齐原 GUI organize_instrumental_files：把主轨道音频提升到 store_dir 顶层供下一级串联读取，其余移入 instrumental/"""
    if not os.path.exists(store_dir):
        return 0
    inst_dir = os.path.join(store_dir, 'instrumental')
    os.makedirs(inst_dir, exist_ok=True)
    moved = 0
    for item in list(os.listdir(store_dir)):
        item_path = os.path.join(store_dir, item)
        if os.path.isdir(item_path) and item != 'instrumental':
            for tf in list(os.listdir(item_path)):
                if tf.lower().endswith(('.wav', '.mp3', '.flac')):
                    tn = os.path.splitext(tf)[0]
                    src = os.path.join(item_path, tf)
                    newname = f'{item}_{tf}'
                    if tn == main_track or tn.lower() == str(main_track).lower():
                        dst = os.path.join(store_dir, newname)
                    else:
                        adir = os.path.join(inst_dir, item)
                        os.makedirs(adir, exist_ok=True)
                        dst = os.path.join(adir, newname)
                    try:
                        if os.path.exists(dst): os.remove(dst)
                        shutil.move(src, dst); moved += 1
                    except Exception as e:
                        print(f'[警告] 整理文件失败 {src}: {e}', flush=True)
            try:
                if not os.listdir(item_path): os.rmdir(item_path)
            except OSError:
                pass
    return moved


def run(cmd, env=None):
    p = subprocess.Popen(cmd, cwd=MSST, env=env)
    return p.wait()

def main():
    if len(sys.argv) < 2:
        print('usage: msst_bridge.py <run|archive|dump_models> [json]'); return 2
    cmd = sys.argv[1]
    args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    if cmd == 'dump_models':
        out = {k: CFG.get(k, {}) for k in ['vocal_models','kara_models','reverb_models','other_models','config_paths','model_types']}
        print('@@JSON@@' + json.dumps(out, ensure_ascii=False)); return 0
    if cmd == 'archive':
        print('@@PROGRESS@@5|准备归档', flush=True)
        root = args.get('store_root') or os.path.join(WORKSPACE, 'output', 'separation')
        if not os.path.isabs(root):
            root = os.path.join(MSST, root)
        root = os.path.normpath(root)
        dest_root = args.get('archive_dir') or os.path.join(WORKSPACE, 'archive')
        os.makedirs(dest_root, exist_ok=True)
        print(f'开始归档到: {dest_root}', flush=True)
        ts = time.strftime('%Y%m%d_%H%M%S')
        for folder in ['separation_results', 'karaoke_results', 'deverb_results', 'denoise_results', 'other_results', 'input']:
            src = os.path.join(root, folder)
            if not os.path.exists(src):
                continue
            dest_folder = os.path.join(dest_root, folder)
            os.makedirs(dest_folder, exist_ok=True)
            for r, dirs, files in os.walk(src, topdown=True):
                rel = os.path.relpath(r, src)
                dd = os.path.join(dest_folder, rel)
                os.makedirs(dd, exist_ok=True)
                for f in files:
                    sf = os.path.join(r, f); df = os.path.join(dd, f)
                    if os.path.exists(df):
                        b, e = os.path.splitext(f); df = os.path.join(dd, f'{b}_{ts}{e}')
                        print(f'【{b}】已存在，重命名为【{os.path.basename(df)}】', flush=True)
                    shutil.move(sf, df)
                    print(f'已移动: {sf} -> {df}', flush=True)
            if folder == 'input':
                for r, dirs, files in os.walk(src, topdown=False):
                    for f in files: os.remove(os.path.join(r, f))
                    for d in dirs: os.rmdir(os.path.join(r, d))
            else:
                shutil.rmtree(src)
            print(f'已完成归档: {folder}', flush=True)
        print('@@PROGRESS@@100|归档完成', flush=True)
        print('归档处理完成'); return 0
    if cmd == 'run':
        current = args.get('input', '')
        tmp_input = None
        if os.path.isfile(current):
            tmp_input = tempfile.mkdtemp(prefix='.msst_input_')
            dst = os.path.join(tmp_input, os.path.basename(current))
            if os.path.abspath(current) != os.path.abspath(dst):
                shutil.copy(current, dst)
            current = tmp_input
        fast = bool(args.get('fast', False))
        tta = bool(args.get('tta', False))
        cpu = bool(args.get('cpu', False))
        store_root = args.get('store_root') or os.path.join(WORKSPACE, 'output', 'separation')
        stages = args.get('stages', {})
        active = [(k, sub, stages.get(k) or 'None') for k, sub in STAGE_DIRS]
        active = [(k, sub, m) for k, sub, m in active if m and m != 'None']
        total = max(1, len(active))
        for stage_i, (kind, sub, model) in enumerate(active):
            base_pct = int(stage_i / total * 100)
            end_pct = int((stage_i + 1) / total * 100)
            print(f'@@RANGE@@{base_pct}|{end_pct}|阶段 {stage_i + 1}/{total}：{model}', flush=True)
            print(f'@@PROGRESS@@{base_pct}|阶段 {stage_i + 1}/{total}：{model}', flush=True)
            paths = CFG.get('config_paths', {}).get(model, [None, None])
            cfg = paths[1] if fast else paths[0]
            if not cfg:
                print(f'[错误] 模型 {model} 没有配置路径'); return 3
            mtype = CFG.get('model_types', {}).get(model, 'unknown')
            ckpt = os.path.join('pretrain', model)
            if not os.path.exists(ckpt):
                print(f'[错误] 缺少模型权重: {ckpt}'); return 3
            if not os.path.exists(cfg):
                print(f'[错误] 缺少配置文件: {cfg}'); return 3
            store_dir = os.path.join(store_root, sub)
            cmdline = [sys.executable, 'inference.py', '--model_type', mtype,
                       '--start_check_point', ckpt, '--input_folder', current,
                       '--store_dir', store_dir, '--extract_instrumental', '--config_path', cfg]
            if tta: cmdline.append('--use_tta')
            if cpu: cmdline.append('--force_cpu')
            print(f'>>> 阶段 {kind}: {model} ({mtype})，配置 {cfg}', flush=True)
            env = os.environ.copy()
            _compat_dir = os.path.join(MSST, '_macos_compat')
            if os.path.isdir(_compat_dir):
                _pp = env.get('PYTHONPATH', '')
                env['PYTHONPATH'] = _compat_dir + (os.pathsep + _pp if _pp else '')
            env['MSST_PROG_START'] = str(base_pct)
            env['MSST_PROG_END'] = str(end_pct)
            env['MSST_PROG_LABEL'] = f'阶段 {stage_i + 1}/{total}：{model}'
            rc = run(cmdline, env=env)
            if rc != 0:
                print(f'[错误] 阶段 {kind} 推理失败，退出码 {rc}'); return rc
            main_track = get_main_track(model)
            moved = organize_stage(store_dir, main_track)
            print(f'阶段 {kind} 完成，主轨道 {main_track} 已整理到 {store_dir} 顶层（共移动 {moved} 个文件），下一级将读取该目录', flush=True)
            print(f'@@PROGRESS@@{end_pct}|阶段 {stage_i + 1}/{total} 完成', flush=True)
            current = store_dir
        if tmp_input:
            shutil.rmtree(tmp_input, ignore_errors=True)
        print('@@PROGRESS@@100|全部阶段完成', flush=True)
        print('全部推理阶段完成'); return 0
    print('unknown command'); return 2

if __name__ == '__main__':
    sys.exit(main())
