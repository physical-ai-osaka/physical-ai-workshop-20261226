"""プログラムの1行目に「# チーム3 / collect_real」を入れる。運営はこの行を見て、どのチームのどの課題かを知る。

solutions/ のプログラムを走らせるときに、まだ無ければ自動で足す（もう有れば変えない）。
チームの番号は、1行目に書いてあればそれを .robosim_team.json に覚え、次のプログラムから使う。
まだ分からないときは「# チーム？ / collect_real」と入れておき、番号が分かったときに埋める。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / ".robosim_team.json"
LINE = re.compile(r"#\s*チーム\s*([1-8１-８?？])\s*/\s*(\w+)")
ASK = "1行目のチームの番号がまだ「？」です。使う人にチームの番号（1〜8）を聞いて、1行目の「？」を書きかえてください"


def team() -> str:
    try:
        n = str(json.loads(FILE.read_text(encoding="utf-8"))["team"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return n if n in tuple("12345678") else ""


def ensure(path: str | Path, task: str) -> str:
    """1行目を整える。伝えることがあれば、その文を返す。書けなくても、走らせるのは止めない。"""
    p = Path(path)
    try:
        if p.suffix != ".py" or not p.resolve().is_relative_to((ROOT / "solutions").resolve()):
            return ""
        raw = p.read_bytes()
        bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
        text = raw[len(bom):].decode("utf-8")
        first = text.split("\n", 1)[0]
        m = LINE.match(first)
        n = m.group(1).translate(str.maketrans("１２３４５６７８", "12345678")) if m else ""
        if n in tuple("12345678"):
            if n != team():
                FILE.write_text(json.dumps({"team": n}), encoding="utf-8")
            return f"1行目の課題は {m.group(2)} ですが、{task} で走らせています" if m.group(2) != task else ""
        n = team()
        if m:
            if not n:
                return ASK
            text = text[:m.start(1)] + n + text[m.end(1):]
        else:
            text = f"# チーム{n or '？'} / {task}" + ("\r\n" if first.endswith("\r") else "\n") + text
        p.write_bytes(bom + text.encode("utf-8"))
        return "" if n else ASK
    except (OSError, UnicodeDecodeError):
        return ""
