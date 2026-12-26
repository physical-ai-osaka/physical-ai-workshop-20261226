"""コマンドラインからの入口。

  uv run robosim setup                     アームのモデルを取ってくる（最初に一度だけ）
  uv run robosim check                     この PC で動くかを確かめる（モデル、課題、見本とチームのプログラム）
  uv run robosim tasks                     課題の一覧
  uv run robosim run solutions/xxx.py      プログラムを走らせて、ブラウザで様子を見る
  uv run robosim eval solutions/xxx.py     配置を変えて何回か走らせ、結果を確かめる
  uv run robosim view                      場面だけをブラウザで見る
  uv run robosim mcp                       Claude Code 用の MCP サーバー（.mcp.json から呼ばれる）
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
import webbrowser
from pathlib import Path


def _check() -> bool:
    """この PC でシミュレータが動くかを、画面なしで確かめる。全部通れば True。"""
    from .flow import build_flow
    from .sim import ARM_URDF, Sim
    from .tasks import TASKS

    ok = True

    def report(name: str, good: bool, note: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(("OK   " if good else "NG   ") + name + (f"  … {note}" if note else ""))

    report("アームのモデル", ARM_URDF.exists(), "" if ARM_URDF.exists() else "先に uv run robosim setup を実行する")
    if not ARM_URDF.exists():
        return False
    from .setup_model import is_current
    if not is_current():
        print("注意 腕の形が古い版です（動きますが、見た目が崩れています）。uv run robosim setup を実行すると直ります")
    sim = Sim(speed=0)
    try:
        for name in TASKS:
            try:
                n = len(sim.reset(name, 0))
                report(f"課題 {name} の場面を作る", n > 0, f"お菓子 {n} 個")
            except Exception as e:
                report(f"課題 {name} の場面を作る", False, str(e))
        programs = sorted(Path("solutions").glob("*.py"))
        for path in programs:
            try:
                build_flow(path.read_text(encoding="utf-8"))
                report(f"{path.as_posix()} を読む", True)
            except Exception as e:
                report(f"{path.as_posix()} を読む", False, f"{type(e).__name__}: {e}")
        t0 = time.perf_counter()
        import tempfile
        probe = Path(tempfile.gettempdir()) / "robosim_check_collect_real.py"
        probe.write_text(_CHECK_PROGRAM, encoding="utf-8")
        r = sim.run_file(str(probe), "collect_real", 0)
        took = time.perf_counter() - t0
        line = next((ln for ln in (r.log or "").splitlines() if ln.startswith("見つけた数")), "")
        good = not r.error and line and int(line.split()[1]) > 0 and float(line.split()[3]) > 0.5
        report("上のカメラで見つけ、手のカメラで撮る（collect_real）", bool(good),
               (line or "") + f"、{took:.0f} 秒" + (f"、{r.error.splitlines()[0]}" if r.error else ""))
        report("画像を作る", bool(r.final_image), "" if r.final_image else "描画できていない")
    finally:
        sim.close()
    print("全部通りました" if ok else "通らなかった所があります")
    return ok


# check で使う、動作確認だけのプログラム（参加者に見せるお手本ではない。PC の外の一時フォルダに書いて走らせる）
_CHECK_PROGRAM = """
@rule("動作の確認", "上のカメラで1枚撮り、トレイの上へ行って手のカメラで1枚撮る")
def check():
    top = scene.overhead_camera(why="確認")
    robot.move_to([0.30, 0.0, 0.12], why="確認")
    shot = robot.hand_camera(why="確認")
    print("見つけた数", int((top["depth"] > 0).mean() * 10), "深さ", round(float((shot["depth"] > 0).mean()), 2))


check()
"""


def _safe_render_default() -> None:
    """Linux で描き方の指定が無いときは、CPU（Mesa のソフト描画）で描く。
    画面用の GPU で描くと固まる PC があるため（運営のロボット PC）。GPU で描きたいときは MUJOCO_GL を自分で決める。"""
    import os

    mesa = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ and os.path.exists(mesa):
        os.environ.update(MUJOCO_GL="egl", __EGL_VENDOR_LIBRARY_FILENAMES=mesa, LIBGL_ALWAYS_SOFTWARE="1")
        os.environ.setdefault("LP_NUM_THREADS", "8")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    _safe_render_default()
    parser = argparse.ArgumentParser(prog="robosim", description="ロボットアームのシミュレータ")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_setup = sub.add_parser("setup", help="アームのモデルを公開元から取ってきて取り込む（最初に一度だけ）")
    p_setup.add_argument("--force", action="store_true", help="入っていても入れ直す")
    sub.add_parser("tasks", help="課題の一覧")
    sub.add_parser("check", help="この PC で動くかを確かめる")
    sub.add_parser("mcp", help="Claude Code 用の MCP サーバーを起動する")
    p_arm = sub.add_parser("arm", help="どちらの実機（arm1・arm2）に合わせて動かすかを選ぶ。名前を省くと今の選択を出す")
    p_arm.add_argument("name", nargs="?", help="arm1 か arm2（チーム1〜4 は arm1、チーム5〜8 は arm2）")

    def common(p):
        p.add_argument("--task", default="collect_real", help="課題の名前")
        p.add_argument("--no-browser", action="store_true", help="ブラウザを開かない")
        p.add_argument("--arm", help="この回だけ arm1 か arm2 に合わせる（ふだんは robosim arm で選んだ方）")

    p_run = sub.add_parser("run", help="プログラムを走らせる")
    p_run.add_argument("path")
    p_run.add_argument("--seed", type=int, default=None, help="お菓子の配置の番号（省くと毎回ランダム）")
    p_run.add_argument("--speed", type=float, default=1.0, help="実時間の何倍で進めるか（0 で最速）")
    common(p_run)

    p_eval = sub.add_parser("eval", help="配置を変えて何回か走らせる")
    p_eval.add_argument("path")
    p_eval.add_argument("--times", type=int, default=5, help="回数（配置は毎回ランダム）")
    p_eval.add_argument("--task", default="collect_real")
    p_eval.add_argument("--arm", help="この回だけ arm1 か arm2 に合わせる（ふだんは robosim arm で選んだ方）")

    p_sub = sub.add_parser("submit", help="プログラムを運営へ提出する（Discord へ送る）")
    p_sub.add_argument("path", nargs="?", help="提出するファイル（例: solutions/my_plan.py）")
    p_sub.add_argument("--team", help="チーム名（例: 3）。一度渡せば覚える")
    p_sub.add_argument("--url", help="運営から配られた提出先の URL。一度渡せば覚える")

    p_view = sub.add_parser("view", help="場面だけを見る")
    p_view.add_argument("--seed", type=int, default=None, help="お菓子の配置の番号（省くとランダム）")
    common(p_view)

    args = parser.parse_args()

    from . import arms
    if args.cmd == "arm":
        if args.name:
            try:
                n = arms.choose(args.name)
            except ValueError as e:
                print(e)
                sys.exit(1)
            print(f"{arms.ARMS[n]['label']}に合わせて動かします（覚えました）")
        else:
            c = arms.chosen()
            print(f"今は{arms.ARMS[c]['label']}に合わせています" if c else
                  "まだ選んでいません（アーム1 として動きます）。uv run robosim arm arm1 か arm2 で選んでください")
        return
    if getattr(args, "arm", None):
        n = arms.normalize(args.arm)
        if not n:
            print(f"アームの名前が分かりません: {args.arm}（arm1 か arm2）")
            sys.exit(1)
        os.environ["ROBOSIM_ARM"] = n

    if args.cmd == "setup":
        from .setup_model import main as setup_main

        setup_main(args.force)
        return

    if args.cmd == "submit":
        from .submit import main as submit_main

        sys.exit(submit_main(args.path, args.team, args.url))

    if args.cmd == "mcp":
        from .mcp_server import main as mcp_main

        mcp_main()
        return

    from .sim import Sim
    from .tasks import TASKS
    from .viewer import start_viewer

    if args.cmd in ("run", "eval"):
        from . import header

        if note := header.ensure(args.path, args.task):
            print(note)

    if args.cmd == "tasks":
        for t in TASKS.values():
            print(f"{t.name}: {t.description}")
        return

    if args.cmd == "check":
        sys.exit(0 if _check() else 1)

    if args.cmd == "eval":
        from .feedback import reflect_many

        sim = Sim(speed=0)
        correct = total = full = 0
        runs = []
        for _ in range(args.times):
            seed = random.randrange(1, 1_000_000)
            r = sim.run_file(args.path, args.task, seed)
            correct += r.score["correct"]
            total += r.score["total"]
            full += bool(r.score.get("success"))
            runs.append(dict(seed=seed, score=r.score, error=r.error, tree=(r.record or {}).get("tree")))
            print((f"配置 {seed}: {r.score['text']}" if "text" in r.score else f"配置 {seed}: {r.score['points']} 点" if "points" in r.score else f"配置 {seed}: 箱に {r.score['count']} 個" if "count" in r.score else f"配置 {seed}: {r.score['correct']} / {r.score['total']}") + (f"  エラー: {r.error.splitlines()[0]}" if r.error else ""))
        if "text" not in r.score:
            print(f"合計 {correct} / {total} 個")
        if "count" not in r.score and "text" not in r.score:
            print(f"全部できた回: {full} / {args.times} 回")
            print("\n# 振り返り\n" + reflect_many(runs))
        sim.close()
        return

    if args.seed is None:
        args.seed = random.randrange(1, 1_000_000)
    print(f"配置 {args.seed}")
    sim = Sim(speed=getattr(args, "speed", 1.0))
    sim.reset(args.task, args.seed)
    url = start_viewer(sim)
    print(f"画面: {url}")
    if not args.no_browser:
        webbrowser.open(url)
        time.sleep(1.5)

    if args.cmd == "run":
        result = sim.run_file(args.path, args.task, args.seed)
        print(result.summary())
        out = Path("outputs")
        out.mkdir(exist_ok=True)
        if result.filmstrip:
            (out / "last_run.jpg").write_bytes(result.filmstrip)
            print(f"途中の様子: {out / 'last_run.jpg'}")
        if args.no_browser:
            sim.close()
            return

    print("Ctrl+C で終わります")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    sim.close()
