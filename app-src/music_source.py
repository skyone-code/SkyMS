#!/usr/bin/env python3
"""Extensible music-source adapter for the native macOS app.

Provider registry (currently: 5sing). New providers only need a class with
search() / resolve() / download() and an entry in PROVIDERS.
"""
import hashlib
import html
import json
import os
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request

WORKSPACE = os.path.expanduser("~/SkyMS")
DEFAULT_OUT = os.path.join(WORKSPACE, "input", "conversion", "sources", "5sing")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
_SSL = ssl._create_unverified_context()


def http_get(url, headers=None, timeout=20, binary=False, limit=None):
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout, context=_SSL) as r:
        data = r.read() if limit is None else r.read(limit)
    return data if binary else data.decode("utf-8", errors="replace")


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def safe_name(s):
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s[:120] or "untitled"


class Provider:
    id = "base"
    name = "Base"

    def search(self, keyword, page=1, category="全部", sort="1"):
        raise NotImplementedError

    def resolve(self, songid, songtype):
        raise NotImplementedError

    def download(self, item, out_dir):
        raise NotImplementedError


class FiveSing(Provider):
    id = "5sing"
    name = "5sing"
    SECRET = "5uytoxQewcvIc1gn1PlNF0T2jbbOzRl5"

    def search(self, keyword, page=1, category="全部", sort="1"):
        """Search songs via the site's JSON endpoint.

        sort: 1=最高人气, 2=最多收藏, 3=最多下载, 4=最新上传
        category: 全部 / 原创 / 翻唱 / 伴奏 -> filter 0/1/2/3
        """
        filter_map = {"全部": 0, "原创": 1, "翻唱": 2, "伴奏": 3}
        try:
            sort_v = int(str(sort))
        except Exception:
            sort_v = 1
        if sort_v not in (1, 2, 3, 4):
            sort_v = 1
        params = urllib.parse.urlencode({
            "keyword": keyword,
            "sort": sort_v,
            "page": int(page),
            "filter": filter_map.get(category, 0),
            "type": 0,
        })
        url = "https://search.5sing.kugou.com/home/json?" + params
        raw = json.loads(http_get(url, headers={"Referer": "https://search.5sing.kugou.com/"}, timeout=20))
        items = []
        for it in (raw.get("list") or []):
            otype = strip_tags(it.get("typeName", ""))
            items.append({
                "provider": self.id,
                "songid": str(it.get("songId", "")),
                "title": strip_tags(it.get("songName", "")),
                "singer": strip_tags(it.get("singer", "")),
                "origin": strip_tags(it.get("originSinger", "")),
                "type": otype or "未知",
                "type_ename": it.get("typeEname") or (it.get("songurl", "").split("/")[-2] if it.get("songurl") else ""),
                "popularity": it.get("popularityCnt", 0),
                "collect_cnt": it.get("collectCnt", 0),
                "download_cnt": it.get("downloadCnt", 0),
                "play_cnt": it.get("playCnt", 0),
                "create_time": it.get("createTime", ""),
                "songurl": it.get("songurl", ""),
                "downloadurl": it.get("downloadurl", ""),
            })
        page_info = raw.get("pageInfo") or {}
        total = page_info.get("totalCount", len(items))
        return {"items": items, "total": total, "page": int(page), "sort": sort_v,
                "category": category, "provider": self.id}

    def _signed_params(self, extra):
        ms = str(int(time.time() * 1000))
        mid = hashlib.md5(f"{time.time()}-{os.getpid()}".encode()).hexdigest()
        p = {
            "clientver": "1000",
            "clienttime": ms,
            "mid": mid,
            "uuid": mid,
            "dfid": "-",
            "appid": "2918",
        }
        p.update(extra)
        keys = sorted(p.keys())
        raw = self.SECRET + "".join(f"{k}={p[k]}" for k in keys) + self.SECRET
        p["signature"] = hashlib.md5(raw.encode("utf-8")).hexdigest()
        return p

    def resolve(self, songid, songtype):
        songtype = (songtype or "fc").strip()
        params = self._signed_params({"songid": str(songid), "songtype": songtype, "version": "6.6.72"})
        url = "https://5sservice.kugou.com/song/getsongurl?" + urllib.parse.urlencode(params)
        headers = {
            "Referer": f"https://5sing.kugou.com/{songtype}/{songid}.html",
            "Origin": "https://5sing.kugou.com",
            "Accept": "application/json, text/javascript, */*; q=0.01",
        }
        last = None
        for attempt in range(4):
            try:
                txt = http_get(url, headers=headers, timeout=20)
                o = json.loads(txt)
                if o.get("errcode") == 20028 or o.get("errcode") == 20029:
                    last = o.get("errmsg") or "访问频繁"
                    time.sleep(2.5 + attempt * 2)
                    continue
                d = o.get("data") or {}
                for k in ("squrl", "hqurl", "lqurl", "squrl_backup", "hqurl_backup", "lqurl_backup"):
                    if d.get(k):
                        return {"url": d[k], "quality": k.replace("_backup", ""), "raw": d}
                return {"url": "", "error": o.get("errmsg") or o.get("message") or "未获取到直链", "raw": o}
            except Exception as e:
                last = str(e)
                time.sleep(1.5)
        return {"url": "", "error": last or "解析失败"}

    def download(self, item, out_dir):
        cover = item if isinstance(item, dict) else {}
        songid = str(cover.get("songid") or cover.get("songId") or "")
        songtype = cover.get("type_ename") or "fc"
        if not songid:
            raise ValueError("缺少 songid")
        r = self.resolve(songid, songtype)
        url = r.get("url", "")
        if not url:
            raise RuntimeError(r.get("error") or "无法获取下载直链（可能需要登录或该歌曲禁止下载）")
        os.makedirs(out_dir, exist_ok=True)
        title = safe_name(cover.get("title") or cover.get("songName") or songid)
        singer = safe_name(cover.get("singer") or "")
        fname = f"{title}-{singer}.mp3" if singer else f"{title}.mp3"
        target = os.path.join(out_dir, fname)
        base, ext = os.path.splitext(target)
        n = 2
        while os.path.exists(target) and os.path.getsize(target) > 0:
            target = f"{base} ({n}){ext}"
            n += 1
        tmp = target + ".part"
        req = urllib.request.Request(url, headers={
            "User-Agent": UA,
            "Referer": f"https://5sing.kugou.com/{songtype}/{songid}.html",
        })
        with urllib.request.urlopen(req, timeout=30, context=_SSL) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                f.write(chunk)
        if os.path.getsize(tmp) < 1024:
            try:
                os.remove(tmp)
            except Exception:
                pass
            raise RuntimeError("下载内容为空")
        os.replace(tmp, target)
        return {"path": target, "filename": os.path.basename(target), "size": os.path.getsize(target), "url": url}


PROVIDERS = {p.id: p for p in (FiveSing(),)}


def main():
    if len(sys.argv) < 2:
        print("usage: music_source.py providers|search|resolve|download <json>", file=sys.stderr)
        sys.exit(2)
    cmd = sys.argv[1]
    raw = sys.argv[2] if len(sys.argv) > 2 else "{}"
    o = json.loads(raw) if raw.strip().startswith("{") else {}
    try:
        if cmd == "providers":
            res = {"providers": [{"id": p.id, "name": p.name} for p in PROVIDERS.values()]}
        else:
            pid = o.get("provider") or next(iter(PROVIDERS))
            p = PROVIDERS.get(pid)
            if p is None:
                raise ValueError(f"未知音源: {pid}")
            if cmd == "search":
                res = p.search(o.get("keyword", ""), int(o.get("page", 1)), o.get("category", "全部"), o.get("sort", "1"))
            elif cmd == "resolve":
                res = p.resolve(o.get("songid", ""), o.get("songtype", "fc"))
            elif cmd == "download":
                res = p.download(o.get("item") or o, o.get("out_dir") or DEFAULT_OUT)
            else:
                raise ValueError("unknown command: " + cmd)
        print("@@JSON@@" + json.dumps(res, ensure_ascii=False), flush=True)
    except Exception as e:
        print("@@JSON@@" + json.dumps({"error": str(e)}, ensure_ascii=False), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()