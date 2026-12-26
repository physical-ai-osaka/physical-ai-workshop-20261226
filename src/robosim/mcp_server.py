"""Claude Code からシミュレータを操作するための MCP サーバー（標準入出力でつなぐ）。

標準出力は MCP の通信に使うので、ここでは print しない。
run_program・evaluate はすぐ戻り、シミュレータは裏で走る。進み具合は run_status、止めるのは stop_run。
"""

from __future__ import annotations

import os
import random
import threading
import time
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer

from . import header
from .sim import WORKSPACE, RobotError, Sim
from .tasks import TASKS
from .viewer import start_viewer

mcp = MCPServer("robosim")
_sim: Sim | None = None
_url = ""
_job: dict | None = None  # 裏で走っている（または走り終わった）実行: kind, path, thread, done, result, stop, progress
_lock = threading.Lock()


def _get() -> Sim:
    global _sim, _url
    if _sim is None:
        _sim = Sim(speed=float(os.environ.get("ROBOSIM_SPEED", "1")))  # 画面で見る速さ（実時間の何倍か）。1 = 実機と同じ速さ
        _sim.reset("collect_real", 0)
        _url = start_viewer(_sim)
    return _sim


def _limit() -> float:
    """いまの課題の制限時間（秒）"""
    t = _sim.task if _sim is not None else None
    return float(t.extra.get("time_limit", 300.0)) if t else 300.0


def _boxes_text(sim: Sim) -> str:
    return "\n".join(f"- {b['name']}（{b['label']}） 位置 {b['position']}" for b in sim.submit(sim.boxes).result())


def _busy() -> str | None:
    if _job is not None and not _job["done"].is_set():
        return (f"いまは {_job['path']} を走らせています。終わるのを run_status で待つか、stop_run で止めてから、"
                "もう一度呼んでください")
    return None


def _start(kind: str, path: str, work) -> str:
    global _job
    with _lock:
        msg = _busy()
        if msg:
            return msg
        job = dict(kind=kind, path=path, done=threading.Event(), result=None, stop=threading.Event(),
                   progress="", started=time.time())

        def body():
            try:
                job["result"] = work(job)
            except RobotError as e:
                job["result"] = [str(e)]
            except BaseException as e:  # noqa: BLE001  落ちても、待っている人に伝える
                job["result"] = [f"実行が止まりました: {type(e).__name__}: {e}"]
            finally:
                job["done"].set()

        job["thread"] = threading.Thread(target=body, name="robosim-job", daemon=True)
        _job = job
        job["thread"].start()
    return ""


def _running_text(sim: Sim) -> str:
    st = sim.status
    count = (st.score or {}).get("count")
    lines = [f"まだ走っています（{_job['path']}、始めてから実際の時間で {time.time() - _job['started']:.0f} 秒）",
             f"シミュレーションの中の時間: {st.sim_time:.0f} 秒 / {_limit():.0f} 秒"]
    if _job["progress"]:
        lines.append(_job["progress"])
    text = (st.score or {}).get("text")
    if text:
        lines.append(f"いまの塔: {text}")
    if count is not None:
        pts = (st.score or {}).get("points")
        lines.append(f"いまの点数: {pts} 点" if pts is not None else f"いま箱に入っている数: {count} 個")
    log = getattr(sim, "_log", None)
    tail = (log.getvalue() if log is not None else "").strip()
    if tail:
        lines.append("プログラムの出力（最後の方）:\n" + "\n".join(tail.splitlines()[-8:]))
    lines.append("人は画面でも様子を見られる: " + _url)
    return "\n".join(lines)


@mcp.tool(structured_output=False)
def list_tasks() -> str:
    """使える課題の一覧と、それぞれの内容を返す。"""
    return "\n".join(f"- {t.name}: {t.description}" for t in TASKS.values())


def _new_seed() -> int:
    """毎回ちがう配置にする（番号は結果に出すだけ。運営が robosim run --seed で同じ配置を再現できる）。"""
    return random.randrange(1, 1_000_000)


@mcp.tool(structured_output=False)
def reset(task: str = "collect_real") -> list:
    """課題を選んで場面を作り直す。お菓子の配置は毎回ランダムに変わる。箱の位置と画像を返す。
    お菓子の位置は返さない（実機と同じく、プログラムの中でカメラを使って調べる）。"""
    if msg := _busy():
        return [msg]
    sim = _get()
    seed = _new_seed()
    try:
        sim.reset(task, seed)
    except RobotError as e:
        return [str(e)]
    text = (f"課題: {task}（配置 {seed}）\n{TASKS[task].description}"
            f"\n\n人が見る画面: {_url}")
    return [text, Image(data=sim.snapshot(), format="jpeg")]


@mcp.tool(structured_output=False)
def run_program(path: str, task: str = "") -> str:
    """Python のプログラム（ファイルのパス）をシミュレータで走らせ始める。すぐ戻る。

    実行の前に場面は毎回作り直され、お菓子の配置は毎回ランダムに変わる。
    走っているあいだも話せる。進み具合と、終わったときの結果（箱に入った数、プログラムの出力、エラー、途中の様子の画像）は
    run_status で見る。途中で止めるときは stop_run。
    """
    p = Path(path)
    if not p.is_file():
        return f"ファイルが見つかりません: {path}"
    if msg := _busy():
        return msg
    sim = _get()
    note = header.ensure(p, task or (sim.task.name if sim.task else "collect_real"))

    def work(job):
        seed = _new_seed()
        result = sim.run_file(p, task or None, seed)
        out: list = [f"（配置 {seed}）\n" + result.summary()]
        if result.filmstrip:
            out.append(Image(data=result.filmstrip, format="jpeg"))
        return out

    return _start("run", str(path), work) or (
        f"{path} を走らせ始めました。実際の時間でも同じくらい（最長 {_limit():.0f} 秒ほど）かかります。\n"
        f"進み具合と結果は run_status で見られます（wait 秒だけ待ってから答えさせることもできる）。止めるときは stop_run。\n"
        f"人が見る画面: {_url}" + (f"\n{note}" if note else ""))


@mcp.tool(structured_output=False)
def evaluate(path: str, task: str = "collect_real", times: int = 5) -> str:
    """同じプログラムを、毎回ランダムな配置で何回か走らせ始める（times は回数、最大 10）。すぐ戻る。
    1回ごとの箱に入った数は run_status で見る。途中で止めるときは stop_run。"""
    p = Path(path)
    if not p.is_file():
        return f"ファイルが見つかりません: {path}"
    if msg := _busy():
        return msg
    sim = _get()
    note = header.ensure(p, task)
    n = max(1, min(int(times), 10))

    def work(job):
        old_speed, sim.speed = sim.speed, 0.0
        lines, correct, total, r = [], 0, 0, None
        try:
            for i in range(n):
                seed = _new_seed()
                if job["stop"].is_set():
                    lines.append("（ここで止めました）")
                    break
                job["progress"] = f"{n} 回中 {i + 1} 回目" + ("\n" + "\n".join(lines) if lines else "")
                r = sim.run_file(p, task, seed)
                if job["stop"].is_set() and r.error and "中止" in r.error:
                    lines.append(f"- {i + 1} 回目（配置 {seed}）: 途中で止めた")
                    break
                correct += r.score["correct"]
                total += r.score["total"]
                note = "" if not r.error else "（" + r.error.splitlines()[0] + "）"
                lines.append(f"- {i + 1} 回目（配置 {seed}）: " + (r.score["text"] if "text" in r.score else f"{r.score['points']} 点" if "points" in r.score
                             else f"箱に {r.score.get('count', r.score['correct'])} 個") + note)
        finally:
            sim.speed = old_speed
        head = f"段の合計 {correct}（{n} 回）" if r is not None and "levels" in r.score else f"合計 {correct} / {total} 個"
        return [head + "\n" + "\n".join(lines)]

    return _start("eval", str(path), work) or (
        f"{path} を配置を変えて {n} 回走らせ始めました。1回ごとの結果は run_status で見られます。止めるときは stop_run。"
        + (f"\n{note}" if note else ""))


@mcp.tool(structured_output=False)
def run_status(wait: int = 0) -> list:
    """run_program・evaluate の進み具合を返す。終わっていれば結果を返す。
    wait（秒、最大 60）を付けると、その間に終われば結果を、終わらなければその時の進み具合を返す。"""
    if _job is None:
        return ["まだ何も走らせていません"]
    _job["done"].wait(max(0, min(int(wait), 60)))
    if _job["done"].is_set():
        return ["走り終わりました（" + _job["path"] + "）\n\n"] + list(_job["result"] or [])
    return [_running_text(_get())]


@mcp.tool(structured_output=False)
def stop_run() -> list:
    """走っている run_program・evaluate を止める。止まった所までの結果を返す。"""
    if _job is None or _job["done"].is_set():
        return ["いま走っているものはありません"]
    _job["stop"].set()
    _get().cancel()
    _job["done"].wait(30)
    if not _job["done"].is_set():
        return ["止めるよう伝えましたが、まだ止まりきっていません。少ししてから run_status で確かめてください"]
    return ["止めました（" + _job["path"] + "）\n\n"] + list(_job["result"] or [])


@mcp.tool(structured_output=False)
def get_state() -> str:
    """手先の今の位置と、動ける範囲を返す。お菓子と箱の位置は返さない（プログラムの中でカメラで調べる）。"""
    sim = _get()

    def read():  # 走っているあいだも読めるよう、シミュレータの順番待ちに並ばずに読む
        return dict(task=sim.task.name, seed=sim.seed,
                    hand=[round(float(v), 3) for v in sim.tcp_position()], workspace=WORKSPACE)

    import json
    return json.dumps(read() if _busy() else sim.submit(read).result(), ensure_ascii=False, indent=1)


@mcp.tool(structured_output=False)
def screenshot(azimuth: float = 160, elevation: float = -40, distance: float = 0.95) -> Image:
    """今の場面の画像を返す。azimuth（水平の向き、度）、elevation（見下ろす角度、度）、distance（距離、m）で視点を変えられる。
    走っているあいだは視点を変えられず、画面と同じ最新の1枚を返す。"""
    sim = _get()
    if _busy() and getattr(sim, "latest_jpeg", None):
        return Image(data=sim.latest_jpeg, format="jpeg")
    return Image(data=_get().snapshot(azimuth, elevation, distance), format="jpeg")


@mcp.tool(structured_output=False)
def choose_arm(name: str = "") -> str:
    """どちらの実機に合わせて動かすかを選ぶ（arm1 か arm2）。チーム1〜4 は arm1、チーム5〜8 は arm2。
    名前を省くと、いま選んでいる方を返す。選んだ方は覚えて、次の reset・run_program・evaluate から使う。
    アームごとに、上のカメラの取り付け位置と、指の最大の開き（arm1 約 77mm、arm2 約 55mm）が違う。"""
    from . import arms
    if not name:
        c = arms.chosen()
        return f"今は{arms.ARMS[c]['label']}に合わせています" if c else "まだ選んでいません（アーム1 として動きます）"
    try:
        n = arms.choose(name)
    except ValueError as e:
        return str(e)
    return f"{arms.ARMS[n]['label']}に合わせて動かします（覚えました。次の実行から使います）"


@mcp.tool(structured_output=False)
def viewer_url() -> str:
    """人がブラウザで見るための画面の URL を返す。"""
    _get()
    return _url


def main() -> None:
    mcp.run()
