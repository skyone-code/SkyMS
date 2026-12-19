#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sky MS · Tela (MiniMax-H3) 的 MCP stdio 服务器。

让 Claude Code / Codex / Cursor 等支持 MCP 的 AI 客户端直接操作 Sky MS 的 Tela 能力：
查状态/模型、改全局设置、读历史/收藏、构建 RefMod、解析分镜 md、提交生成、等待/取消任务、单独超分。
只使用 Python 标准库，直接复用同目录的 tela_bridge.py，不需要启动 HTTP 服务。

配置示例：
{
  "mcpServers": {
    "sky-ms-tela": {
      "command": "/usr/bin/python3",
      "args": ["<Sky MS.app>/Contents/Resources/app-src/sky_tela_mcp.py"]
    }
  }
}
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tela_bridge as tb  # noqa: E402

VERSION = "1.0.0"
REAL_OUT = sys.stdout.buffer
JOB_DIR = Path(tb.OUTPUT_DIR) / ".mcp_jobs"
BRIDGE = str(HERE / "tela_bridge.py")

MODES = ["t2v", "i2v", "fl2v", "ref", "img", "extend", "dub"]
SLOTS = {
    "ref": ["refs（人物/参考图、主参考视频、附加参考视频、音频参考按列表顺序；也可分别用 ref_pics / ref_video / ref_vids / ref_audio 自动顺序）"],
    "img": ["refs / img_refs（参考图，最多按 H3-Image 支持数量）"],
    "fl2v": ["first_frame", "last_frame"],
    "i2v": ["first_frame"],
    "extend": ["extend_path"],
    "dub": ["dub_path", "refs（可选参考图）"],
}


class AppError(Exception):
    pass


@contextlib.contextmanager
def quiet():
    """桥接函数里的 print/进度不能写进 MCP 的 stdout，否则会破坏 JSON-RPC。"""
    old = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        sys.stdout = old


def T(name, desc, props=None, required=None):
    return {"name": name, "description": desc, "inputSchema": {"type": "object", "properties": props or {}, "required": required or []}}


TOOLS = [
    T("app_status", "Sky MS 的 Tela 状态：运行时是否安装、模型目录、核心模型是否齐全、输出目录、正在跑的 MCP 任务。"),
    T("describe_app", "一次拿全：生成模式、payload 字段说明、素材槽位、当前模型/RefMod/Dial/超分模型列表、Tela 全局设置。开始生成前先调一次。"),
    T("get_settings", "读取 Tela 全局设置（显卡/速度、模型精度、缓存、CRF、输出编码等）与可用模型提示。"),
    T("update_settings", "修改并保存 Tela 全局设置；下次生成立即生效。字段见 get_settings 返回值里的 settings。",
      {"settings": {"type": "object", "description": "要修改的设置项，例如 {\"gpu_limit\":\"80\",\"spectral\":\"on\",\"step_cache\":\"liteca\",\"crf\":16}"}}, ["settings"]),
    T("list_assets", "列出可用主模型、RefMod、Dial、latent 放大模型、像素超分模型。"),
    T("list_history", "读取历史记录。", {"mode": {"type": "string", "description": "可选过滤：t2v/i2v/fl2v/ref/img/upscale/extend/dub"}, "favorite": {"type": "boolean"}, "query": {"type": "string"}, "limit": {"type": "integer"}}),
    T("star_history", "收藏或取消收藏一条历史。", {"id": {"type": "string"}, "favorite": {"type": "boolean"}}, ["id"]),
    T("delete_history", "删除一条历史；delete_file=true 时连成片文件一起删。", {"id": {"type": "string"}, "delete_file": {"type": "boolean"}}, ["id"]),
    T("parse_storyboard", "解析 FeiHou 分镜 md（===== FEIHOU_SHOT n ===== 分块）。传本机路径或直接传 text；返回分镜块和错误。", {"path": {"type": "string"}, "text": {"type": "string"}}),
    T("build_refmod", "用人物/物品参考图构建 RefMod，保存到模型目录 refmods/<name>.safetensors。",
      {"name": {"type": "string", "description": "英文字母数字开头，1-49 位"}, "refs": {"type": "array", "items": {"type": "string"}, "description": "参考图绝对路径"},
       "concept": {"type": "string"}, "description": {"type": "string"}, "retention": {"type": "number"}, "max_seconds": {"type": "number"}}, ["name", "refs"]),
    T("generate", "按 payload 提交一次 Tela 生成（与 App 内生成走同一个 tela_bridge.py）。wait=false 立即返回 job_id；wait=true 等完成再返回（默认最多 1800 秒，可设 timeout_sec）。payload 字段见 describe_app。",
      {"payload": {"type": "object", "description": "生成参数对象（同 App 的 payload）；也可直接把字段平铺在本工具参数里"},
       "wait": {"type": "boolean"}, "timeout_sec": {"type": "integer"}}),
    T("wait_for_jobs", "等待一个或多个生成任务完成；超时返回当前状态。",
      {"job_ids": {"type": "array", "items": {"type": "string"}}, "timeout_sec": {"type": "integer"}}, ["job_ids"]),
    T("cancel_job", "取消一个正在运行或排队的 MCP 生成任务。", {"job_id": {"type": "string"}}, ["job_id"]),
    T("cancel_all", "取消所有由 MCP 启动且仍在运行的任务。"),
    T("upscale_history_item", "把一条已完成的视频/图片历史单独做像素超分（不再生成），结果作为新历史。name 见 list_assets 的 upscalers id。",
      {"id": {"type": "string"}, "upscaler": {"type": "string", "description": "relayvsr-x2 / relayvsr-x4 / seedvr2 / seedvr2-7b / seedvr2-7b-sharp"}}, ["id"]),
    T("cache_report", "查看 Tela 缓存占用与位置。"),
    T("cache_clean", "清理指定缓存路径（先 cache_report 获取 paths）。", {"paths": {"type": "array", "items": {"type": "string"}}}, ["paths"]),
    T("get_log", "读取某个 MCP 任务日志的最后几行；不填 job_id 时读输出目录最近一份 .tela_*.log。", {"job_id": {"type": "string"}, "lines": {"type": "integer"}}),
]


def _quiet_call(fn, *args):
    with quiet():
        return fn(*args)


def _jobpaths(jid):
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    return JOB_DIR / (jid + ".log"), JOB_DIR / (jid + ".pid"), JOB_DIR / (jid + ".cancel")


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _snapshot(jid):
    logp, pidp, cancelp = _jobpaths(jid)
    text = ""
    try:
        text = logp.read_text("utf-8", errors="replace")
    except OSError:
        pass
    for line in reversed(text.splitlines()):
        if line.startswith("@@JSON@@"):
            try:
                obj = json.loads(line[len("@@JSON@@"):])
                if isinstance(obj, dict):
                    if obj.get("ok") is False:
                        return {"job_id": jid, "status": "failed", "done": True, "error": obj.get("error") or "失败", "result": obj}
                    obj = dict(obj)
                    obj.update({"job_id": jid, "status": "done", "done": True})
                    return obj
            except Exception:
                pass
    if cancelp.exists():
        return {"job_id": jid, "status": "cancelled", "done": True, "error": "已取消"}
    pid = 0
    try:
        pid = int(pidp.read_text().strip())
    except Exception:
        pass
    if pid and _alive(pid):
        tail = [x for x in text.splitlines() if x and not x.startswith("@@")][-3:]
        return {"job_id": jid, "status": "running", "done": False, "tail": tail}
    if not pidp.exists():
        return {"job_id": jid, "status": "unknown", "done": False}
    tail = [x for x in text.splitlines() if x and not x.startswith("@@")][-6:]
    return {"job_id": jid, "status": "failed", "done": True, "error": "\n".join(tail[-4:]) or "任务已退出但未返回结果", "tail": tail}


def _start_job(payload):
    payload = dict(payload or {})
    jid = str(payload.get("job_id") or uuid.uuid4().hex[:12])
    payload["job_id"] = jid
    try:
        _q = _quiet_call(tb._validate_and_build, payload)
    except Exception as e:
        raise AppError(str(e))
    logp, pidp, cancelp = _jobpaths(jid)
    if cancelp.exists():
        try:
            cancelp.unlink()
        except OSError:
            pass
    lf = open(str(logp), "wb")
    try:
        proc = subprocess.Popen(
            [sys.executable, BRIDGE, "run", json.dumps(payload, ensure_ascii=False)],
            stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE.parent), start_new_session=True, close_fds=True,
        )
    finally:
        lf.close()
    pidp.write_text(str(proc.pid))
    return jid


def _job_universe():
    ids = []
    if JOB_DIR.is_dir():
        for p in sorted(JOB_DIR.glob("*.pid"), key=lambda x: x.stat().st_mtime, reverse=True):
            ids.append(p.stem)
    return ids


def _wait(ids, timeout):
    end = time.time() + max(1, min(float(timeout or 1800), 7200))
    while True:
        jobs = [_snapshot(i) for i in ids]
        if all(j.get("done") for j in jobs):
            return {"done": True, "jobs": jobs}
        if time.time() >= end:
            return {"done": False, "jobs": jobs}
        time.sleep(1.5)


def _history_list(a):
    hist = _quiet_call(tb.read_history)
    out = []
    mode = str(a.get("mode") or "").strip()
    fav = a.get("favorite")
    q = str(a.get("query") or "").lower().strip()
    for h in hist:
        if mode and str(h.get("mode") or "") != mode:
            continue
        if fav is not None and bool(h.get("favorite")) != bool(fav):
            continue
        if q:
            hay = ((h.get("prompt") or "") + " " + (h.get("output_name") or "") + " " + (h.get("output") or "")).lower()
            if q not in hay:
                continue
        out.append(h)
    limit = int(a.get("limit") or 30)
    return out[:limit]


def call(name, a):
    a = a or {}
    if name == "app_status":
        st = _quiet_call(tb.cmd_status, {})
        jobs = [_snapshot(i) for i in _job_universe()]
        running = [j for j in jobs if j.get("status") in ("running", "unknown")]
        st = dict(st)
        st["running_jobs"] = running
        return st
    if name == "describe_app":
        assets = _quiet_call(tb.cmd_assets_info, {})
        settings = _quiet_call(tb.cmd_settings_get, {})
        status = _quiet_call(tb.cmd_status, {})
        return {
            "app": "Sky MS · Tela (MiniMax-H3)",
            "modes": MODES,
            "slots": SLOTS,
            "payload_fields": {
                "mode": "t2v 文生视频 / i2v 图生视频(首帧) / fl2v 首尾帧 / ref 参考生视频(人物图+视频+音频) / img 生图 / extend 续写 / dub 配音",
                "prompt": "提示词；ref 模式用 <Picture N>/<Video N>/<Audio N>；对白写 <d>[Chinese] 台词</d>",
                "negative_prompt": "负向提示词", "width": "宽", "height": "高", "duration": "视频时长秒", "frames": "帧数（24fps，会自动吸附 17k+5）",
                "steps": "步数", "cfg": "CFG", "sampler": "如 euler/lcm/res_multistep", "seed": "整数或 -1 随机", "shift": "SLG/Shift", "slg": "off 或 4:1:0.0:3:0.5", "guidance": "off / t2v 等",
                "checkpoint": "auto 或模型文件名", "refs": "素材绝对路径列表：ref 模式按 人物图→参考视频→附加视频→音频 顺序；img 模式是参考图",
                "ref_pics/ref_video/ref_vids/ref_audio": "可选，MCP 会按槽位拼成 refs（ref 模式）",
                "img_refs": "可选，img 模式参考图", "first_frame": "首帧图", "last_frame": "尾帧图",
                "extend_path": "续写输入视频", "dub_path": "配音输入视频", "audio": "auto/forced/generate/off",
                "window_enabled/window_seconds/window_overlap_seconds/window_blend/window_rope": "长视频分窗口",
                "use_control/control_path/control_strength/control_start/control_end": "ControlNet（Depth-Anything-V2 白模或控制图）",
                "use_turbo_lora": "Turbo 8 步 LoRA", "use_dwd": "t2v/i2v/fl2v 启用 pi-H3 DWD 加速 Adapter（需已下载 DWD 模型）",
                "knots": "自定义步进 knots（逗号分隔）；Pika 6 步等 LoRA 预设会自动套用",
                "storyboard_path": "ref 模式分镜 md 路径（会自动转 --shots）",
                "canvas_path/mask_path/mask_invert/mask_grow/mask_feather/denoise/facefix": "局部重绘 / FaceFix",
                "remake": "ref 模式开启 Viggle Remake", "refmods": "[{name,strength,copies}]", "dials": "[{file,strength,hold}]",
                "upscaler_name": "成片像素超分 id", "latent_upscaler": "{mode:'refine'|'split',model,scale,s1,s2,denoise}",
                "name": "输出文件名（不含扩展名）", "job_id": "任务 id（可省略）",
            },
            "status": status, "assets": assets, "settings": settings,
            "notes": ["模型权重缺的请在 Sky MS「模型管理 → H3 视频模型 / 环境依赖」下载；MCP 不自动下模型。",
                      "img 模式输出 .png，其余输出 .mp4；生成结果会自动写入 App 的历史记录。",
                      "全局 Spectral / LiteCa 遇到不兼容模式（生图、续写、配音、Remake、分窗口、ControlNet、局部重绘）会自动跳过并在结果 disabled_features 里说明。"],
        }
    if name == "get_settings":
        return _quiet_call(tb.cmd_settings_get, {})
    if name == "update_settings":
        return _quiet_call(tb.cmd_settings_set, {"settings": a.get("settings") or {}})
    if name == "list_assets":
        return _quiet_call(tb.cmd_assets_info, {})
    if name == "list_history":
        return {"ok": True, "items": _history_list(a)}
    if name == "star_history":
        return _quiet_call(tb.cmd_history_favorite, {"id": a["id"], "favorite": a.get("favorite", True)})
    if name == "delete_history":
        return _quiet_call(tb.cmd_delete_history, {"id": a["id"], "delete_file": bool(a.get("delete_file"))})
    if name == "parse_storyboard":
        if a.get("text"):
            md = _quiet_call(tb._parse_storyboard_md, a["text"])
            if not md.get("blocks") and md.get("errors"):
                raise AppError(md["errors"][0])
            return {"ok": True, "count": len(md["blocks"]), "total_seconds": md["total_seconds"], "blocks": md["blocks"], "errors": md["errors"]}
        return _quiet_call(tb.cmd_storyboard_parse, {"path": a.get("path")})
    if name == "build_refmod":
        return _quiet_call(tb.cmd_refmod_build, a)
    if name == "generate":
        payload = a.get("payload")
        if not isinstance(payload, dict):
            payload = {k: v for k, v in a.items() if k not in ("wait", "timeout_sec")}
        payload = dict(payload)
        # 允许按槽位分传参考素材，自动拼成 refs
        if payload.get("mode") == "ref" and not payload.get("refs"):
            merged = []
            for k in ("ref_pics", "ref_video", "ref_vids", "ref_audio"):
                v = payload.get(k)
                if isinstance(v, str):
                    merged.append(v)
                elif isinstance(v, list):
                    merged.extend([str(x) for x in v if x])
            if merged:
                payload["refs"] = merged
        if payload.get("mode") == "img" and not payload.get("refs") and payload.get("img_refs"):
            payload["refs"] = payload.get("img_refs")
        jid = _start_job(payload)
        if a.get("wait"):
            res = _wait([jid], a.get("timeout_sec") or 1800)
            jobs = res.get("jobs") or []
            if jobs:
                out = dict(jobs[0])
                out["done"] = res.get("done")
                return out
            return {"ok": True, "job_id": jid, "status": "unknown", "done": False}
        snap = _snapshot(jid)
        return {"ok": True, "job_id": jid, "status": snap.get("status") or "running", "log": str(JOB_DIR / (jid + ".log"))}
    if name == "wait_for_jobs":
        return _wait([str(x) for x in (a.get("job_ids") or [])], a.get("timeout_sec") or 600)
    if name == "cancel_job":
        jid = str(a.get("job_id") or "")
        logp, pidp, cancelp = _jobpaths(jid)
        snap = _snapshot(jid)
        if snap.get("done"):
            return {"ok": True, "job_id": jid, "already_done": True, "status": snap.get("status")}
        cancelp.write_text(str(time.time()))
        pid = 0
        try:
            pid = int(pidp.read_text().strip())
        except Exception:
            pass
        if pid:
            try:
                os.killpg(pid, 15)
            except Exception:
                try:
                    os.kill(pid, 15)
                except Exception:
                    pass
        return {"ok": True, "job_id": jid, "status": "cancelled"}
    if name == "cancel_all":
        out = []
        for jid in _job_universe():
            snap = _snapshot(jid)
            if not snap.get("done"):
                out.append(call("cancel_job", {"job_id": jid}))
        return {"ok": True, "cancelled": out}
    if name == "upscale_history_item":
        hist = _quiet_call(tb.read_history)
        item = next((h for h in hist if str(h.get("id")) == str(a["id"])), None)
        if not item:
            raise AppError("历史里没有这一条")
        if not item.get("output") or not os.path.isfile(str(item.get("output"))):
            raise AppError("这条历史没有可用的输出文件")
        name = a.get("upscaler") or a.get("name") or "relayvsr-x2"
        return _quiet_call(tb.cmd_upscale, {"src": item["output"], "upscaler": name, "job_id": uuid.uuid4().hex[:12]})
    if name == "cache_report":
        return _quiet_call(tb.cmd_cache_info, {})
    if name == "cache_clean":
        return _quiet_call(tb.cmd_cache_clear, {"paths": a.get("paths") or []})
    if name == "get_log":
        lines = int(a.get("lines") or 60)
        jid = str(a.get("job_id") or "").strip()
        if jid:
            logp = JOB_DIR / (jid + ".log")
        else:
            cands = sorted(Path(tb.OUTPUT_DIR).glob(".tela_*.log"), key=lambda x: x.stat().st_mtime, reverse=True)
            logp = cands[0] if cands else JOB_DIR / "none.log"
        try:
            txt = logp.read_text("utf-8", errors="replace")
        except OSError:
            txt = ""
        return {"ok": True, "path": str(logp), "lines": txt.splitlines()[-lines:]}
    raise AppError("没有这个工具：" + name)


def send(msg):
    REAL_OUT.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
    REAL_OUT.flush()


def handle(m):
    mid, method, params = m.get("id"), m.get("method"), m.get("params") or {}
    if method == "initialize":
        want = params.get("protocolVersion") or "2024-11-05"
        return {"protocolVersion": want if want in ("2024-11-05", "2025-03-26", "2025-06-18") else "2025-03-26",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "sky-ms-tela", "title": "Sky MS · Tela (MiniMax-H3)", "version": VERSION},
                "instructions": "控制 Sky MS 的 Tela 视频/生图引擎。先调 describe_app 看模式、payload 字段和模型；用 generate 提交任务并用 wait_for_jobs 等待结果。生成与 App 历史共用同一份输出目录。"}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            out = call(name, args)
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=1)}]}
        except AppError as e:
            return {"content": [{"type": "text", "text": str(e)}], "isError": True}
        except Exception as e:
            return {"content": [{"type": "text", "text": "%s: %s" % (type(e).__name__, e)}], "isError": True}
    if mid is None:
        return None
    raise LookupError(method)


def main():
    for line in sys.stdin.buffer:
        line = line.strip()
        if not line:
            continue
        try:
            m = json.loads(line.decode("utf-8-sig"))
        except Exception:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue
        try:
            res = handle(m)
            if m.get("id") is not None and m.get("method", "").startswith("notifications/") is False:
                if res is None:
                    res = {}
                send({"jsonrpc": "2.0", "id": m.get("id"), "result": res})
        except LookupError:
            if m.get("id") is not None:
                send({"jsonrpc": "2.0", "id": m.get("id"), "error": {"code": -32601, "message": "Method not found"}})
        except Exception as e:
            if m.get("id") is not None:
                send({"jsonrpc": "2.0", "id": m.get("id"), "error": {"code": -32603, "message": str(e)}})
            print("sky_tela_mcp error: %s" % e, file=sys.stderr)


if __name__ == "__main__":
    main()
