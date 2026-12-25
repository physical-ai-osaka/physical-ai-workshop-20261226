"""参加者のプログラムから使う関数。

プログラムの中では robot と scene が最初から使える（import は要らない）。
実機でも同じ名前・同じ引数の関数を用意する想定なので、ここに無い方法でロボットを動かさない。
"""

from __future__ import annotations

import numpy as np

from .sim import (FINGER_MAX, HOLD_SPEED, HOVER_Z, MAX_SPEED, RAD_TO_WIDTH, READY_POS, WORKSPACE,
                  RobotError, Sim)
from .tasks import BOXES, KINDS, box_half, box_wall


OPEN_WIDTH = 0.06  # つかむ前の指の開き [m]（上限はアーム1 が 0.077、アーム2 が約 0.055）
# カメラで測るとき（Sim.perception == "camera"）
LOOK_POS = np.array([0.15, 0.0, 0.19])  # 上のカメラで撮る前に、手先をここへ上げて机の上を空ける


class Scene:
    """机の上にある物の情報を返す。"""

    def __init__(self, sim: Sim, robot: "Robot | None" = None):
        self._sim = sim
        self._robot = robot

    def objects(self) -> list[dict]:
        """お菓子の一覧。

        1つ分は {"name": "hichew_1", "kind": "hichew", "label": "ハイチュウ", "angle": 30,
        "position": [x, y, z], "in_box": None か箱の名前}。
        上のカメラで撮って測った値（腕がカメラの邪魔にならないよう、撮る前に手先を少し上げて手前に寄せる）。
        """
        s = self._sim
        if s.perception == "truth":
            return s.objects()
        if self._robot is not None:
            self._robot._clear_view()
        return s.measure_objects()

    def boxes(self) -> list[dict]:
        """箱の一覧。1つ分は {"name": "blue_box", "label": "箱（ミニコンテナ）", "position": [x, y, z], ...}。課題によって置いてある箱が違う。"""
        return self._sim.boxes()

    def position(self, name: str) -> list[float]:
        """名前で指定した物（お菓子か箱）の今の位置 [x, y, z]。"""
        if name in BOXES and (not self._sim.task or name in self._sim.task.boxes):
            return [BOXES[name]["pos"][0], BOXES[name]["pos"][1], 0.0]
        if self._sim.perception != "truth":
            if name not in self._sim._measured:
                raise RobotError(f"{name!r} という物はありません。scene.objects() で名前を確かめてください")
            return [round(float(v), 3) for v in self._sim._measured[name]["position"]]
        if name not in self._sim.items:
            raise RobotError(f"{name!r} という物はありません。scene.objects() で名前を確かめてください")
        return [round(float(v), 3) for v in self._sim.position(name)]


class Robot:
    """ロボットアームを動かす。位置は [x, y, z]（メートル）。"""

    def __init__(self, sim: Sim):
        self._sim = sim
        self._carry_z = HOVER_Z

    # ---- プログラムから呼ぶ関数（動作を記録してから、下の本体を呼ぶ） ----
    # どの関数にも why（なぜそうするかの短い説明）を付けられる。画面の「動きの記録」に出る。

    def move_to(self, position, speed: float = 0.10, why: str = "") -> None:
        """手先を position までまっすぐ動かす。speed は m/s（上限 0.12、物を持っているときは 0.06）。"""
        with self._act(f"手先を {self._fmt(position)} へ動かす", why):
            self._move_to(position, speed)

    def open_gripper(self, width: float = OPEN_WIDTH, why: str = "") -> None:
        """グリッパを開く。width は開き幅（メートル。上限はアーム1 が 0.077、アーム2 が約 0.055）。"""
        with self._act(f"グリッパを {float(width) * 1000:.0f} mm に開く", why):
            self._open_gripper(width)

    def close_gripper(self, why: str = "") -> None:
        """グリッパを閉じる。"""
        with self._act("グリッパを閉じる", why):
            self._close_gripper()

    def rotate_gripper(self, angle_deg: float | None, why: str = "") -> None:
        """真上から見たグリッパの向きを変える（度、-90〜90）。None で無理のない向きに戻す。"""
        text = "グリッパの向きを戻す" if angle_deg is None else f"グリッパを {float(angle_deg):.0f} 度に向ける"
        with self._act(text, why):
            self._rotate_gripper(angle_deg)

    def wait(self, seconds: float, why: str = "") -> None:
        """その場で待つ。"""
        with self._act(f"{float(seconds):.1f} 秒待つ", why):
            self._wait(seconds)

    def home(self, why: str = "") -> None:
        """開始の位置に戻る。"""
        with self._act("開始の位置に戻る", why):
            self._home()

    def _act(self, text: str, why: str):
        trace = self._sim.trace
        if trace._depth == 0 and not trace.in_rule:
            raise RobotError(
                "ロボットを動かす処理は、@rule(\"名前\", \"説明\") を付けた関数の中に書いてください。"
                "ルールの外では動かせません"
            )
        return trace.action(text, why)

    def _fmt(self, target) -> str:
        if isinstance(target, dict) and "name" in target:
            target = target["name"]
        if isinstance(target, str):
            if target in BOXES:
                return f"{BOXES[target]['label']}（{target}）"
            kind = target.rsplit("_", 1)[0]
            return f"{KINDS[kind]['label']}（{target}）" if kind in KINDS else target
        try:
            return "[" + ", ".join(f"{float(v):.2f}" for v in target) + "]"
        except Exception:
            return str(target)

    # ---- 本体 ----
    # つかむ・置くの手順と数値は、実機のコード（斜めに差し込む、少しずつ閉じて触れたら止める）に合わせてある。

    def position(self) -> list[float]:
        """手先（指のパッドの中心）の今の位置 [x, y, z]。"""
        return [round(float(v), 3) for v in self._sim.tcp_position()]

    def gripper_width(self, why: str = "") -> float:
        """指の今の開き幅 [m]（両方の指のあいだ）。12/25: 実機と同じく、指のモーターの今の角度から出す。
        物をはさんでいれば、ほぼその物の幅。運ぶ途中で落とすと、閉じきった幅（約 4mm）になる"""
        s = self._sim
        s._advance(0.5)  # 実機はグリッパの状態を読むのに 0.5 秒ほどかかる
        return round(max(0.0042, float(s.gripper_width())), 4)  # 実機は閉じきっても指先がそろわず 4mm（gripper.py の表）

    def _holding(self) -> bool:
        """（中で使うだけ）最後に close_gripper したとき、指が何かに触れて止まっていれば True。
        12/25: 参加者の命令からは外した。持っているかは gripper_width() を見て、参加者が自分で決める"""
        s = self._sim
        return bool(s.grip_contact and s.gripper_width() > 0.004)

    def _move_to(self, position, speed: float = 0.10) -> None:
        s = self._sim
        goal = self._check(position)
        limit = HOLD_SPEED if self._holding() else MAX_SPEED
        speed = float(np.clip(speed, 0.02, limit))
        start = s._pos_cmd.copy()
        dist = float(np.linalg.norm(goal - start))
        if dist > 1e-4:
            s._advance(max(dist / speed, 0.4), target_pos=goal, start_pos=start)
        s._advance(0.3)
        miss = float(np.linalg.norm(s.tcp_position() - goal))
        if miss > 0.015:
            print(f"注意: 手先が目標の位置から {miss * 100:.1f} cm 離れた所で止まりました")

    def _open_gripper(self, width: float = OPEN_WIDTH) -> None:
        s = self._sim
        from . import arms  # 12/25: アーム2 の指は約 55mm まで（実機の命令の上限）。アーム1 は 77mm
        width = float(np.clip(width, 0.0, min(2 * FINGER_MAX, arms.get()["grip_max"])))
        s.grip_contact = False
        # 12/26: 0.45 秒かけて少しずつ開く。一度に開くと指が秒速 1 m 近くで動き、軽いお菓子が片方の指について横へ飛ぶ
        now, n = float(s.gripper_width()), 9
        for i in range(1, n + 1):
            s.data.ctrl[s._fin_u] = (now + (width - now) * i / n) / 2
            s._advance(0.05)
        s._advance(0.15)

    def _close_gripper(self) -> None:
        """少しずつ閉じ、指が指令についてこなくなったら「触れた」とみなして、少し押し込んで止める。"""
        s = self._sim
        step = 0.05 * RAD_TO_WIDTH  # 実機は 0.05 rad ずつ、0.15 秒おき
        lag = 0.08 * RAD_TO_WIDTH  # 指令との差が 0.08 rad を超えたら接触
        squeeze = 0.08 * RAD_TO_WIDTH  # 触れてから押し込む量
        cmd = float(2 * s.data.ctrl[s._fin_u][0])
        s.grip_contact = False
        while cmd > 0:
            cmd = max(0.0, cmd - step)
            s.data.ctrl[s._fin_u] = cmd / 2
            s._advance(0.15)
            actual = s.gripper_width()
            if actual - cmd > lag:
                s.data.ctrl[s._fin_u] = max(0.0, actual - squeeze) / 2
                s.grip_contact = True
                break
        s._advance(0.3)

    def _rotate_gripper(self, angle_deg: float | None) -> None:
        s = self._sim
        pos = s._pos_cmd
        phi = float(np.arctan2(pos[1], pos[0]))
        if angle_deg is not None and not -90 <= float(angle_deg) <= 90:
            raise RobotError("グリッパの向きは -90 〜 90 度で指定してください")
        if angle_deg is not None or s._yaw is not None:
            # 指は左右対称なので、いまの向きから 90 度以内で届く側へ回す
            def near(a: float) -> float:
                return phi + (a - phi + np.pi / 2) % np.pi - np.pi / 2
            start = phi if s._yaw is None else near(s._yaw)
            target = phi if angle_deg is None else near(float(np.deg2rad(angle_deg)))
            steps = max(1, int(abs(target - start) / 0.05))
            for k in range(1, steps + 1):
                s._yaw = start + (target - start) * k / steps
                s._advance(0.08, target_pos=pos.copy(), start_pos=pos.copy())
            if angle_deg is None:
                s._yaw = None
        s._advance(0.4, target_pos=s._pos_cmd.copy(), start_pos=s._pos_cmd.copy())

    def _wait(self, seconds: float) -> None:
        self._sim._advance(float(np.clip(seconds, 0.0, 10.0)))

    def _home(self) -> None:
        self._rotate_gripper(None)
        self._move_to(READY_POS)

    def _clear_view(self) -> None:
        """上のカメラで撮る前に、手先を机の上から上げて手前に寄せる。"""
        s = self._sim
        if np.linalg.norm(s.tcp_position() - LOOK_POS) > 0.02:
            self._rotate_gripper(None)
            self._move_to(LOOK_POS)

    def _resolve(self, target) -> np.ndarray:
        s = self._sim
        if isinstance(target, dict) and "name" in target:
            target = target["name"]
        if isinstance(target, str):
            if target in BOXES:
                return np.array([BOXES[target]["pos"][0], BOXES[target]["pos"][1], 0.0])
            if s.perception != "truth":
                if target not in s._measured:
                    raise RobotError(f"{target!r} という物はありません。scene.objects() で名前を確かめてください")
                return np.array(s._measured[target]["position"], dtype=float)
            if target not in s.items:
                raise RobotError(f"{target!r} という物はありません。scene.objects() で名前を確かめてください")
            return s.position(target)
        p = np.asarray(target, dtype=float).reshape(-1)
        if p.shape != (3,):
            raise RobotError("位置は [x, y, z] の3つの数で指定してください")
        return p

    @staticmethod
    def _check(position) -> np.ndarray:
        p = np.asarray(position, dtype=float).reshape(-1)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise RobotError("位置は [x, y, z] の3つの数で指定してください")
        if "r" in WORKSPACE:
            # 12/25: 動ける範囲は、アームの土台を中心にした円（真上から見て）。四角だと、四隅は腕が届かないのに
            # 範囲の中で、左右の端の手前は届くのに範囲の外だった（「普通はロボットアームを中心とする円」）
            r = float(np.hypot(p[0], p[1]))
            lo, hi = WORKSPACE["r"]
            if not lo <= r <= hi or p[0] < WORKSPACE["x_min"]:
                raise RobotError(
                    f"[{p[0]:.3f}, {p[1]:.3f}] は動ける範囲の外です（土台の中心から {lo} 〜 {hi} m の円の中で、"
                    f"x は {WORKSPACE['x_min']} 以上。今は {r:.3f} m）。ロボットは動かしていません"
                )
        for axis, v in zip("xyz", p):
            if axis not in WORKSPACE:
                continue
            lo, hi = WORKSPACE[axis]
            if not lo <= v <= hi:
                raise RobotError(
                    f"{axis}={v:.3f} は動ける範囲の外です（{axis} は {lo} 〜 {hi}）。"
                    "ロボットは動かしていません"
                )
        return p
