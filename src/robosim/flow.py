"""参加者のプログラムを読んで、流れ図（フローチャート）の形にまとめる。

プログラムは実行せず、文の並びだけを見る。図の部品はそれぞれ「何行目から何行目か」を持っていて、
画面は「いま実行している行」を含む部品だけを光らせる。
"""

from __future__ import annotations

import ast

VERBS = {
    "pick": "つかむ", "place": "置く", "home": "開始の位置に戻る", "move_to": "手先を動かす",
    "open_gripper": "グリッパを開く", "close_gripper": "グリッパを閉じる",
    "rotate_gripper": "グリッパの向きを変える", "wait": "待つ",
}
# 低レベルモードの arm の命令とセンサー
ARM_VERBS = {
    "move_tip": "手先を動かす", "move_joints": "関節を動かす", "open": "グリッパを開く", "close": "グリッパを閉じる",
    "wait": "待つ", "overhead": "上のカメラで撮る", "hand": "手のカメラで撮る",
}
_OBJECTS = {"robot": VERBS, "arm": ARM_VERBS}


def build_flow(code: str) -> list[dict]:
    """図の一覧を返す。先頭が「プログラム全体」、あとはルールを書いた順。読めないときは空。"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    src = code.splitlines()
    rules: dict[str, tuple[str, str]] = {}  # 関数名 -> (ルール名, 説明)
    helpers: dict[str, str] = {}  # ルールでない関数で、中で arm／robot の命令を使うもの -> 最初の命令の言葉
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef,)):
            info = _rule_info(node)
            if info:
                rules[node.name] = info
    for _ in range(3):  # 道具の関数が別の道具を呼ぶ形も拾う
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name not in rules and node.name not in helpers:
                for sub in ast.walk(node):
                    if not isinstance(sub, ast.Call):
                        continue
                    f = sub.func
                    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.attr in _OBJECTS.get(f.value.id, {}):
                        helpers[node.name] = _OBJECTS[f.value.id][f.attr]
                        break
                    if isinstance(f, ast.Name) and f.id in helpers:
                        helpers[node.name] = helpers[f.id]
                        break

    def comment(line: int) -> str:
        text = src[line - 1] if 0 < line <= len(src) else ""
        return text.split("#", 1)[1].strip() if "#" in text else ""

    def robot_call(node) -> ast.Call | None:
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name) and sub.func.attr in _OBJECTS.get(sub.func.value.id, {})):
                return sub
        return None

    def rule_call(node) -> str | None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in rules:
                return sub.func.id
        return None

    def text_of(v) -> str | None:
        """文字の定数か f 文字列なら、その文（f 文字列の {...} は「○○」にする）。"""
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            return v.value
        if isinstance(v, ast.JoinedStr):
            return "".join(p.value if isinstance(p, ast.Constant) else "○○" for p in v.values)
        return None

    def why_of(call: ast.Call, positional: bool = False) -> str:
        for kw in call.keywords:
            if kw.arg == "why" and text_of(kw.value) is not None:
                return text_of(kw.value)
        if positional:  # 道具の関数は、文字の引数を理由とみなす
            for a in call.args:
                if text_of(a) is not None:
                    return text_of(a)
        return ""

    def helper_call(node) -> ast.Call | None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in helpers:
                return sub
        return None

    def span(node) -> dict:
        return dict(a=node.lineno, b=getattr(node, "end_lineno", node.lineno))

    def simple(node) -> dict | None:
        call = robot_call(node)
        if call is not None:
            return dict(type="action", text=_OBJECTS[call.func.value.id][call.func.attr], why=why_of(call), **span(node))
        name = rule_call(node)
        if name is not None:
            return dict(type="call", text=rules[name][0], description=rules[name][1], fn=name, **span(node))
        call = helper_call(node)
        if call is not None:
            return dict(type="action", text=helpers[call.func.id], why=why_of(call, positional=True), **span(node))
        return None

    def block(stmts, top: bool = False, tail: bool = False) -> list[dict]:
        """tail: ルールの本体そのもの（最後の return は、そのままルールの枠の出口へつながるので、箱にしない）。"""
        out: list[dict] = []
        for i, st in enumerate(stmts):
            if isinstance(st, ast.If):
                call = robot_call(st.test)
                text = comment(st.lineno)
                rname = rule_call(st.test)
                if call is None and rname is not None:
                    # 「ルールを呼んで、その結果で分かれる」: ルールの箱と、結果を確かめるひし形の 2 つに分ける
                    out.append(dict(type="call", text=rules[rname][0], description=rules[rname][1], fn=rname,
                                    a=st.lineno, b=st.lineno))
                    neg = isinstance(st.test, ast.UnaryOp) and isinstance(st.test.op, ast.Not)
                    text = text or ("うまくいかなかった？" if neg else "うまくいった？")
                    out.append(dict(type="if", text=text, why="", act=True, yes=block(st.body), no=block(st.orelse), **span(st)))
                    continue
                if call is not None:
                    # 「動かして、その結果で分かれる」は、動作の四角と、結果を確かめるひし形の2つに分ける
                    out.append(dict(type="action", text=_OBJECTS[call.func.value.id][call.func.attr], why=why_of(call), a=st.lineno, b=st.lineno, do=True))
                    text = text or ("つかめた？" if call.func.attr == "pick" else "できた？")
                elif not text:
                    text = (ast.get_source_segment(code, st.test) or "条件") + " ？"
                out.append(dict(type="if", text=text, why="", act=call is not None,
                                yes=block(st.body), no=block(st.orelse), **span(st)))
            elif isinstance(st, (ast.For, ast.While)):
                name = ""
                it = st.iter if isinstance(st, ast.For) else st.test
                if (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "loop"
                        and it.args and isinstance(it.args[0], ast.Constant)):
                    name = str(it.args[0].value)
                text = name or comment(st.lineno) or "くり返し"
                out.append(dict(type="loop", text=text, name=name, body=block(st.body), **span(st)))
            elif isinstance(st, ast.Continue):
                out.append(dict(type="jump", text="次の1つへ", **span(st)))
            elif isinstance(st, ast.Break):
                out.append(dict(type="jump", text="くり返しを抜ける", **span(st)))
            elif isinstance(st, ast.Return):
                node = simple(st)
                if node:
                    out.append(node)
                if not (tail and i == len(stmts) - 1):
                    # 途中で抜ける所: 箱は作らず、画面で矢印をルールの枠の出口へ伸ばす
                    out.append(dict(type="exit", text="", **span(st)))
            elif isinstance(st, (ast.With, ast.Try)):
                out.extend(block(st.body))
            elif isinstance(st, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            else:
                node = simple(st)
                if node:
                    out.append(node)
                elif not top and comment(st.lineno) and isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    out.append(dict(type="step", text=comment(st.lineno), **span(st)))
        return out

    bodies = {n.name: block(n.body, tail=True) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in rules}

    def inline(nodes: list[dict], stack: tuple) -> list[dict]:
        """ルールを呼ぶ所に、そのルールの中身を入れる。全体が1つの図になる。"""
        out = []
        for n in nodes:
            n = dict(n)
            for key in ("yes", "no", "body"):
                if key in n:
                    n[key] = inline(n[key], stack)
            if n["type"] == "call":
                fn = n.pop("fn")
                n["body"] = [] if fn in stack else inline(bodies[fn], stack + (fn,))
            out.append(n)
        return out

    return [dict(name="プログラム全体", description="", a=0, b=0, top=True, body=inline(block(tree.body, top=True), ()))]


def judge_lines(charts: list[dict]) -> set[int]:
    """動作の結果で分かれる「もしも」の行。動作が終わった直後に、ひし形を少しのあいだ光らせる。"""
    lines: set[int] = set()

    def walk(nodes):
        for n in nodes:
            if n["type"] == "if" and n.get("act"):
                lines.add(n["a"])
            for key in ("yes", "no", "body"):
                walk(n.get(key, []))

    for c in charts:
        walk(c["body"])
    return lines


def dwell_lines(charts: list[dict]) -> set[int]:
    """一瞬で通り過ぎる部品（もしも・くり返しの入口・計算だけの手順）の行。画面で少し止めて見せる。"""
    lines: set[int] = set()

    def walk(nodes):
        for n in nodes:
            if n["type"] in ("step", "jump", "loop") or (n["type"] == "if" and not n.get("act")):
                lines.add(n["a"])
            for key in ("yes", "no", "body"):
                walk(n.get(key, []))

    for c in charts:
        walk(c["body"])
    return lines


def _rule_info(fn: ast.FunctionDef) -> tuple[str, str] | None:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "rule":
            args = [a.value for a in dec.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            if args:
                return args[0], args[1] if len(args) > 1 else ""
    return None
