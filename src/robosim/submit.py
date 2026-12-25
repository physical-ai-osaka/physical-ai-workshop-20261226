"""プログラムを運営へ提出する（Discord の Webhook へファイルを送る）。

  uv run robosim submit solutions/my_plan.py --team 3 --url https://discord.com/api/webhooks/...

チーム名と URL は一度渡せば .robosim_submit.json に覚えるので、2回目からは
  uv run robosim submit solutions/my_plan.py
だけでよい。URL は当日運営が配る（リポジトリには書かない）。
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONF = ROOT / ".robosim_submit.json"
HOSTS = ("https://discord.com/api/webhooks/", "https://discordapp.com/api/webhooks/",
         "https://ptb.discord.com/api/webhooks/", "https://canary.discord.com/api/webhooks/")
MAX_BYTES = 1_000_000


def _load() -> dict:
    try:
        return json.loads(CONF.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(conf: dict) -> None:
    CONF.write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding="utf-8")


def _check_program(path: Path) -> str | None:
    """送る前の確かめ。だめならその理由を返す。"""
    if not path.is_file():
        return f"ファイルが見つかりません: {path}"
    if path.suffix != ".py":
        return "提出できるのは .py のファイルだけです"
    data = path.read_bytes()
    if len(data) > MAX_BYTES:
        return "ファイルが大きすぎます（1MB まで）"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "ファイルの文字コードが UTF-8 ではありません"
    try:
        compile(text, str(path), "exec")
    except SyntaxError as e:
        return f"プログラムに書き間違いがあります（{e.lineno} 行目: {e.msg}）"
    if "@rule(" not in text:
        return "@rule(...) の付いたルールがありません"
    return None


def _post(url: str, content: str, filename: str, data: bytes) -> None:
    boundary = uuid.uuid4().hex
    payload = json.dumps({"content": content, "allowed_mentions": {"parse": []}}, ensure_ascii=False)
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"payload_json\"\r\n"
        f"Content-Type: application/json\r\n\r\n".encode() + payload.encode("utf-8") + b"\r\n",
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"files[0]\"; filename=\"{filename}\"\r\n"
        f"Content-Type: text/x-python\r\n\r\n".encode() + data + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    req = urllib.request.Request(
        url, data=b"".join(parts), method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "User-Agent": "DiscordBot (robosim-submit, 1.0)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        r.read()


def main(path: str | None, team: str | None, url: str | None) -> int:
    conf = _load()
    url = url or os.environ.get("ROBOSIM_SUBMIT_URL") or conf.get("url")
    team = team or conf.get("team")
    if url and not url.startswith(HOSTS):
        print("この URL は Discord の Webhook ではありません。運営から配られた URL をそのまま渡してください")
        return 1
    if not url:
        print("提出先の URL が決まっていません。運営から配られた URL を --url で渡してください\n"
              "  例: uv run robosim submit solutions/my_plan.py --team 3 --url https://discord.com/api/webhooks/...")
        return 1
    if not team:
        print("チーム名が決まっていません。--team で渡してください（例: --team 3）")
        return 1
    team = str(team).strip()
    if path is None:
        _save({**conf, "url": url, "team": team})
        print(f"提出先を覚えました（チーム {team}）。提出するときはファイルを付けて実行してください")
        return 0

    p = Path(path)
    bad = _check_program(p)
    if bad:
        print(f"提出しませんでした。{bad}")
        return 1
    safe_team = "".join(c if c.isalnum() else "_" for c in team)[:20] or "team"
    stamp = time.strftime("%H%M%S")
    filename = f"team{safe_team}_{stamp}.py" if not safe_team.lower().startswith("team") else f"{safe_team}_{stamp}.py"
    from . import arms
    c = arms.chosen()
    arm = arms.ARMS[c]["label"] if c else "アーム未選択"
    content = f"チーム {team}（{arm}）の提出です（{p.name}、{time.strftime('%H:%M:%S')}）"
    try:
        _post(url, content, filename, p.read_bytes())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            print("提出できませんでした。URL が間違っているか、もう使えません。運営に確かめてください")
        else:
            print(f"提出できませんでした（Discord の返事 {e.code}）。少し待ってもう一度試してください")
        return 1
    except (urllib.error.URLError, OSError) as e:
        print(f"提出できませんでした。インターネットにつながっているか確かめてください（{e}）")
        return 1
    _save({**conf, "url": url, "team": team})
    print(f"提出しました: {filename}（チーム {team}）。運営がシミュレータで確かめてから実機で動かします")
    return 0
