"""ためし（12/24）: 出来合いの scene.objects() を使わず、上のカメラの生の写真から自分で見つける。

- scene.objects() は使えない（呼ぶとエラー）
- 代わりに scene.overhead_camera() で、上のカメラ（RealSense D435i）の写真を 1 枚撮れる。返す形は robot.hand_camera() と同じ
- 実物の上のカメラと同じくらい崩す: 深さのばらつき（カメラの中）、物のふちの抜け・浮いた点、かたまった抜け、
  色と深さの画素のずれ、カメラの位置の校正のずれ（1回の実行の間は同じ。机の上で 1〜2cm）
"""
import numpy as np

from robosim import api, arms
from robosim.sim import RobotError

from . import basic

SETTLE_S = 1.0   # 腕をよけてから、揺れが収まるのを待つ
SHOOT_S = 3.0    # 撮って、写真を受け取るまで（実機は 1280×720 を毎秒 15 枚で、明るさがそろうまで 16 枚ほど読む。12/25 夜 arm2 で 2.8〜3.5 秒）
# 実物の上のカメラ（机から 0.82m）に近づける崩れ。机の上で 1.5cm ほど見える点がずれる（実物の上のカメラのずれと同じくらい）
OVERHEAD = dict(basic.HAND, MIN_RANGE=0.28, EDGE_JUMP=0.006, EDGE_DROP=0.5, HOLE_FRAC=0.01, SHIFT_PX=2,
                CAL_MM=1.0, CAL_DEG=0.3, FLAT_MM=15.0, JIT_MM=2.5,
                WAVE_MM=0.8, WAVE_PX=30)  # 実機の上のカメラは、何も無い机の上で 0.8〜1.0mm うねる（12/22 の写真）


def overhead_camera(self, why: str = "") -> dict:
    """上のカメラで 1 枚撮る（撮る前に、腕をカメラの邪魔にならない所へよける）。返す形は robot.hand_camera() と同じ。

    - color: 色の写真（高さ×幅×3、0〜255 の RGB）
    - depth: 深さ（高さ×幅、メートル。カメラからの奥行き。0 は測れなかった所）
    - K: カメラの中身の値（3×3）
    - T_base_cam: カメラの位置と向き（4×4。カメラの座標 x 右・y 下・z 前 → アームの座標）
    """
    robot = self._robot
    if robot is None:
        raise RobotError("scene.overhead_camera() はプログラムの中でだけ使えます")
    with robot._act("上のカメラで撮る", why):
        robot._clear_view()
        robot._wait(SETTLE_S)
        s = self._sim
        color, depth, T = basic.shoot_real(s, "overhead")
        robot._wait(float(arms.get().get("overhead_shoot_s", SHOOT_S)))  # アームごと（arm2 はカメラを開いたまま）
        c = s.cams["overhead"]
        K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])
        return dict(color=color, depth=depth, K=K, T_base_cam=T)


def _no_objects(self, *a, **k):
    raise RobotError("scene.objects() はこの課題では使えません。scene.overhead_camera() で上のカメラの写真を撮り、"
                     "お菓子の位置は自分で見つけてください")


def _no_boxes(self, *a, **k):  # 12/25: 箱の場所も渡さない。上のカメラの写真から見つける
    raise RobotError("scene.boxes() はこの課題では使えません。箱の場所も、scene.overhead_camera() の写真（深さ）から"
                     "自分で見つけてください（箱は高さ 8.0cm の半透明のミニコンテナ）")


api.Scene.overhead_camera = overhead_camera
api.Scene.objects = _no_objects
api.Scene.boxes = _no_boxes
