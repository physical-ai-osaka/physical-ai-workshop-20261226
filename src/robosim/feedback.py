"""結果の振り返り（チームにだけ返す文）。比べる数字や順位は出さない。

「ここまでできた」と「次はここを直すと良さそう」の形で書く。ルールの木の記録（docs/記録の形式.md の tree）だけから作るので、
シミュレータでも実機でも同じ関数を使える（numpy も要らない）。
"""

from __future__ import annotations

NAMES = {"hichew": "ハイチュウ", "chocoball": "チョコボール", "tirol": "チロル", "blackthunder": "ブラックサンダー",
         "ramune": "ラムネ"}


def item_name(name: str) -> str:
    kind = name.rsplit("_", 1)[0]
    return NAMES.get(kind, kind)


def _rules(tree: dict) -> list[dict]:
    """木の中のルール（命令とくり返しを除く）を、深い方から順に返す。同じ名前は回数を足す。"""
    found: dict[str, dict] = {}

    def walk(n: dict, depth: int) -> None:
        if n.get("kind", "rule") == "rule" and depth > 0:
            r = found.setdefault(n["name"], dict(name=n["name"], description=n.get("description", ""), ok=0, fail=0,
                                                 calls=0, depth=depth, last=""))
            r["ok"] += n.get("ok", 0)
            r["fail"] += n.get("fail", 0)
            r["calls"] += n.get("calls", 0)
            r["depth"] = max(r["depth"], depth)
            r["last"] = n.get("last") or r["last"]
        for c in n.get("children", []):
            walk(c, depth + 1)

    walk(tree, 0)
    return sorted(found.values(), key=lambda r: -r["depth"])


def reflect(score: dict, error: str | None, tree: dict | None, time_limit: float | None = None,
            sim_time: float | None = None) -> str:
    """1 回分の振り返り。"""
    good: list[str] = []
    next_: list[str] = []
    total = score.get("total", 0)
    correct = score.get("correct", 0)
    missed = list(score.get("not_in_box", [])) + list(score.get("wrong_box", []))
    total = 0 if "tower_mm" in score else total
    done = [n for n in score.get("items", [])] if score.get("items") else []
    if "tower_mm" in score:
        lv = score.get("levels", correct)
        if lv >= 2:
            good.append(f"タワーは {lv} 段、{score['tower_mm']} mm でした。10 秒立っていました。")
        elif lv == 1:
            good.append("印の四角に 1 個置けました。次は 2 段目です。")
        missed = []
    elif score.get("goal") == "lift":
        if correct:
            good.append("お菓子をつかんで、机から持ち上げられました。")
    elif total:
        if correct:
            good.append(f"{total} 個中 {correct} 個を正しい箱に入れられました。")
    rules = _rules(tree or {})
    worked = [r for r in rules if r["ok"]]
    if worked:
        names = "、".join(f"「{r['name']}」" for r in sorted(worked, key=lambda r: r["depth"])[:6])
        good.append(f"うまく動いたルール: {names}")
    # 次に直すと良さそうな所: 失敗の多い、いちばん深いルール（原因に近い所）から
    failing = sorted([r for r in rules if r["fail"]], key=lambda r: (-r["depth"], -r["fail"]))
    for r in failing[:2]:
        next_.append(f"「{r['name']}」が {r['calls']} 回中 {r['fail']} 回うまくいきませんでした。"
                     f"ルールの木でこの部品の中を見て、どの命令の後で止まったかを確かめると良さそうです。")
    if error:
        last = error.strip().splitlines()[-1]
        if "時間切れ" in last or last == "timeout":
            next_.append(f"制限時間（{time_limit or 300:.0f} 秒）に届きました。動きを速くする（遠回りを減らす、速さを上げる）と、もっと運べそうです。")
        elif "SafetyError" in error or "安全" in last:
            next_.append(f"安全の囲いが動きを止めました: {last.split(': ', 1)[-1]}  理由の文のとおりに、行き先か順番を直すと進めます。")
        else:
            next_.append(f"プログラムが途中で止まりました: {last}")
    if missed:
        by = {}
        for n in score.get("not_in_box", []):
            by.setdefault("箱の外", []).append(item_name(n))
        for n in score.get("wrong_box", []):
            by.setdefault("違う箱", []).append(item_name(n))
        parts = [f"{where}: {'、'.join(v)}" for where, v in by.items()]
        next_.append("まだ運べていない物（" + " ／ ".join(parts) + "）。この物の回のルールの木を見ると、見つけ方かつかみ方のどちらで止まったかが分かります。")
    if not good:
        good.append("プログラムは最後まで走りました。" if not error else "プログラムを走らせて、記録が取れました。")
    if not next_ and "tower_mm" in score:
        next_.append("もう 1 段、積めるかを試してみましょう（平たい物を下に、小さい物を上に、など）。")
    if not next_ and correct == total:
        next_.append("配置を変えて（--times 10）、毎回同じように動くかを確かめてみましょう。")
    return "ここまでできた:\n" + "\n".join("- " + g for g in good) + "\n次はここを直すと良さそう:\n" + "\n".join("- " + n for n in next_)


def reflect_many(results: list[dict]) -> str:
    """配置を変えた何回か分の振り返り（自分たちの安定を確かめる道具）。results: {seed, score, error, tree}。"""
    n = len(results)
    full = sum(bool(r["score"].get("success")) for r in results)
    items = sum(r["score"].get("correct", 0) for r in results)
    total = sum(r["score"].get("total", 0) for r in results)
    first = results[0]["score"] if results else {}
    if "tower_mm" in first:
        hs = [r["score"].get("tower_mm", 0) for r in results]
        lines = [f"{n} 回のうち {full} 回、2 段以上積めました（いちばん高かった回 {max(hs)} mm）。"]
    elif first.get("goal") == "lift":
        lines = [f"{n} 回のうち {full} 回、持ち上げられました。"]
    elif full:
        lines = [f"{n} 回のうち {full} 回、全部できました（入れられた数 {total} 個中 {items} 個）。"]
    elif items:
        lines = [f"{n} 回で、合わせて {total} 個中 {items} 個を入れられました（全部できた回はまだありません）。"]
    else:
        lines = [f"{n} 回走らせて、記録が取れました（まだ箱に入った物はありません）。"]
    agg: dict[str, dict] = {}
    for r in results:
        for x in _rules(r.get("tree") or {}):
            a = agg.setdefault(x["name"], dict(x, ok=0, fail=0, calls=0))
            a["ok"] += x["ok"]
            a["fail"] += x["fail"]
            a["calls"] += x["calls"]
    failing = sorted([a for a in agg.values() if a["fail"]], key=lambda a: (-a["fail"], -a["depth"]))
    if failing:
        lines.append("うまくいかないことがあったルール（回数の多い順）:")
        lines += [f"- 「{a['name']}」 {a['calls']} 回中 {a['fail']} 回" for a in failing[:4]]
    bad = [r for r in results if not r["score"].get("success")]
    if bad:
        r = bad[0]
        lines.append(f"配置 {r['seed']} の回の振り返り（ここから直すと良さそう）:")
        lines.append(reflect(r["score"], r.get("error"), r.get("tree")))
    elif n:
        lines.append("どの配置でも全部できました。難しい段階（課題.md）に進んでも良さそうです。")
    return "\n".join(lines)
