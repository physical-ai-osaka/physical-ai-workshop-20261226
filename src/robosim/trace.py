"""ルール（説明の付いた部品）と動作の記録。

参加者のプログラムは @rule("名前", "説明") を付けた関数でルールを書く。
ここでは、どのルールがどの入れ子で呼ばれたかの木と、ロボットの動作の記録を持ち、画面に出す形にまとめる。
"""

from __future__ import annotations

import functools
import sys
from contextlib import contextmanager


class RuleError(Exception):
    """ルールの書き方の誤り（名前や説明が無い、など）"""


class _Node:
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.children: list[_Node] = []
        self.calls = 0
        self.state = "idle"  # idle / running / done / error
        self.kind = "rule"  # rule / loop / action（低レベルの命令。木の葉）
        self.iterations: list[dict] = []  # loop のとき、1回分ごとの {label, state}
        self.ok = 0  # うまくいった回数（ルール: 例外なしで、False 以外を返した。命令: 例外なし）
        self.fail = 0  # うまくいかなかった回数（ルール: 例外か、False を返した）
        self.last = ""  # 最後の結果: ok / fail / error

    def child(self, name: str, description: str) -> "_Node":
        for c in self.children:
            if c.name == name:
                return c
        node = _Node(name, description)
        self.children.append(node)
        return node

    def view(self) -> dict:
        return dict(name=self.name, description=self.description, calls=self.calls, state=self.state,
                    kind=self.kind, iterations=self.iterations, ok=self.ok, fail=self.fail, last=self.last,
                    children=[c.view() for c in self.children])


class Trace:
    def __init__(self, clock=lambda: 0.0, on_change=lambda: None, filename: str = ""):
        self._filename = filename
        self.seen: set[int] = set()  # 一度でも実行した行
        self.lines: list[int] = []  # いま実行中の、参加者のプログラムの行（呼び出し元から内側へ）
        self.judging = False  # 動作の結果を確かめている所（画面でひし形を光らせる）
        self.after_action = None  # 動作が1つ終わるたびに呼ぶ関数（画面で少し止めるため）
        self._clock = clock
        self._on_change = on_change
        self.defined: list[dict] = []
        self.root = _Node("プログラム全体", "")
        self.root.state = "running"
        self.root.calls = 1
        self._stack = [self.root]
        self.actions: list[dict] = []
        self._depth = 0

    # ---- プログラムに渡すもの ----

    def rule(self, name: str = "", description: str = ""):
        """ルールを1つ定義する。@rule("名前", "なぜ・何をするかの説明") を関数の上に書く。"""
        if not isinstance(name, str) or not name.strip():
            raise RuleError('@rule には名前が要ります。例: @rule("離れている物から取る", "隣を押さないため")')
        if not isinstance(description, str) or len(description.strip()) < 5:
            raise RuleError(f'ルール「{name}」に説明がありません。@rule("{name}", "なぜ・何をするか") のように書いてください')
        name, description = name.strip(), description.strip()

        def decorate(fn):
            if not callable(fn):
                raise RuleError("@rule は関数の上に書いてください")
            self.defined.append(dict(name=name, description=description))

            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                node = self._stack[-1].child(name, description)
                node.calls += 1
                node.state = "running"
                depth = len(self._stack)
                self._stack.append(node)
                self._mark()
                self._on_change()
                failed = True
                try:
                    result = fn(*args, **kwargs)
                    failed = False
                    node.state = "done"
                    if result is False:  # False を返したら「うまくいかなかった」（やり直しの判断などに使う）
                        node.fail += 1
                        node.last = "fail"
                    else:
                        node.ok += 1
                        node.last = "ok"
                    return result
                except BaseException:
                    node.state = "error"
                    node.fail += 1
                    node.last = "error"
                    raise
                finally:
                    self._unwind(depth, failed)
                    self._on_change()

            return wrapper

        return decorate

    def loop(self, name: str = "", items=None):
        """くり返しを1つ記録しながら回す。for obj in loop("お菓子を1つずつ", scene.objects()): のように使う。

        items は一覧か、回数（整数）。画面には「何個中の何個目か」と、1回分ごとの進み具合が出る。
        """
        if not isinstance(name, str) or not name.strip():
            raise RuleError('loop には名前が要ります。例: for obj in loop("お菓子を1つずつ", scene.objects()):')
        if items is None:
            raise RuleError(f'loop("{name}", …) には、くり返す一覧か回数を渡してください')
        seq = list(range(1, items + 1)) if isinstance(items, int) else list(items)
        node = self._stack[-1].child(name.strip(), "")
        node.kind = "loop"
        node.calls += 1
        node.state = "running"
        # 中身（種類など）は、その番が来て初めて見せる。先に全部が分かっているようには見せない
        node.iterations = [dict(label=f"{i + 1}個目", state="idle") for i in range(len(seq))]
        self._stack.append(node)
        self._on_change()
        try:
            for i, x in enumerate(seq):
                node.iterations[i]["state"] = "running"
                node.iterations[i]["label"] = f"{i + 1}個目: {self._label(x, i)}"
                self._mark()
                self._on_change()
                yield x
                node.iterations[i]["state"] = "done"
            node.state = "done"
        except GeneratorExit:  # break で抜けたとき
            for it in node.iterations:
                if it["state"] == "running":
                    it["state"] = "done"
            if node.state == "running":
                node.state = "done"
            raise
        finally:
            if node in self._stack:
                del self._stack[self._stack.index(node):]
            self._on_change()

    @staticmethod
    def _label(item, index: int) -> str:
        if isinstance(item, dict):
            return str(item.get("label") or item.get("name") or f"{index + 1}回目")
        if isinstance(item, str):
            return item
        if isinstance(item, int):
            return f"{item}回目"
        return f"{index + 1}回目"

    def _unwind(self, depth: int, failed: bool) -> None:
        """入れ子を depth まで戻す。途中で例外が出て閉じられなかったくり返しに、状態を付ける。"""
        for node in self._stack[depth:]:
            if node.kind == "loop" and node.state == "running":
                node.state = "error" if failed else "done"
                for it in node.iterations:
                    if it["state"] == "running":
                        it["state"] = "error" if failed else "done"
        del self._stack[depth:]

    # ---- ロボットの関数から呼ぶ ----

    @property
    def in_rule(self) -> bool:
        return len(self._stack) > 1

    @contextmanager
    def action(self, text: str, why: str = "", command: str = "", args: dict | None = None):
        """動作を1つ記録する。入れ子の内側の動作（pick の中の move_to など）は記録しない。

        command（低レベルの命令の名前）があれば、いまのルールの下に、その命令の葉を作って回数と結果を数える。
        """
        entry = None
        leaf = None
        if self._depth == 0:
            entry = dict(t=round(float(self._clock()), 1), text=text, why=str(why or ""),
                         rule=self._stack[-1].name if self.in_rule else "", state="running", result="",
                         path=[n.name for n in self._stack[1:]])
            if command:
                entry["command"] = command
                entry["args"] = args or {}
                leaf = self._stack[-1].child(command, text)
                leaf.kind = "action"
                leaf.calls += 1
                leaf.state = "running"
            self.actions.append(entry)
            self._mark()
            self._on_change()
        self._depth += 1
        try:
            yield entry if entry is not None else {}
            if entry is not None:
                entry["state"] = "done"
            if leaf is not None:
                leaf.state, leaf.last = "done", "ok"
                leaf.ok += 1
        except BaseException as e:
            if entry is not None:
                entry["state"] = "error"
                entry["error"] = str(e).splitlines()[0] if str(e) else type(e).__name__
            if leaf is not None:
                leaf.state, leaf.last = "error", "error"
                leaf.fail += 1
            raise
        finally:
            self._depth -= 1
            if entry is not None:
                self._on_change()
                if entry["state"] == "done" and self.after_action is not None:
                    self.after_action()

    def _mark(self) -> None:
        """呼び出しの連なりをたどって、参加者のプログラムのどの行を実行中かを覚える。"""
        lines = []
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_filename == self._filename:
                lines.append(frame.f_lineno)
            frame = frame.f_back
        self.lines = lines[::-1]
        self.seen.update(lines)

    def on_line(self, frame) -> None:
        """参加者のプログラムが新しい行に進むたびに呼ばれる。"""
        self._mark_from(frame)
        self._on_change()

    def _mark_from(self, frame) -> None:
        lines = []
        while frame is not None:
            if frame.f_code.co_filename == self._filename:
                lines.append(frame.f_lineno)
            frame = frame.f_back
        self.lines = lines[::-1]
        self.seen.update(lines)

    def stage(self, text: str) -> None:
        """いまの動作の中の、細かい段階（近づく・差し込む など）を画面に出す。"""
        for entry in reversed(self.actions):
            if entry["state"] == "running":
                entry["stage"] = text
                self._on_change()
                return

    def finish(self, ok: bool) -> None:
        self.lines = []
        self._unwind(1, not ok)
        self.root.state = "done" if ok else "error"
        self._on_change()

    # ---- 見せる形 ----

    def view(self) -> dict:
        return dict(tree=self.root.view(), actions=self.actions[-60:],
                    path=[n.name for n in self._stack[1:]], lines=self.lines, seen=sorted(self.seen),
                    judging=self.judging)

    def record(self, **meta) -> dict:
        """記録の JSON（シミュレータと実機で共通の形。docs/記録の形式.md）。"""
        return dict(format="robosim-trace", version=1, **meta, tree=self.root.view(), actions=self.actions,
                    rules=self.defined)

    def text_tree(self) -> str:
        lines: list[str] = []

        def walk(node: _Node, depth: int) -> None:
            mark = "（エラー）" if node.state == "error" else ""
            if node.kind == "loop":
                done = sum(1 for it in node.iterations if it["state"] == "done")
                lines.append("  " * depth + f"- くり返し「{node.name}」 {done} / {len(node.iterations)} 回{mark}")
            elif node.kind == "action":
                lines.append("  " * depth + f"- [命令] {node.name} ×{node.calls}" + (f"（失敗 {node.fail}）" if node.fail else ""))
            else:
                res = f"（できた {node.ok}・できなかった {node.fail}）" if node.fail else ""
                lines.append("  " * depth + f"- {node.name} ×{node.calls}{res}{mark}: {node.description}")
            for c in node.children:
                walk(c, depth + 1)

        for c in self.root.children:
            walk(c, 0)
        return "\n".join(lines) if lines else "（ルールは1つも呼ばれませんでした）"
