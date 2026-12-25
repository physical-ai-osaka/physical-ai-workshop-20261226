"""シミュレータの中の仮想カメラ（上の D435i、手の D405）。色と、色の画像に合わせた深度を描く。

値は assets/cameras.json。local_assets/calib/ に実物の校正ファイル（d435i.json・d405.json・d405_handeye.json）が
あれば、そちらの内部パラメータと取り付け位置を使う（d435i.json に T_base_cam が入ったら、上のカメラもそれで置く）。

座標: 実物の校正はアームの台座の座標（FK、J_OFFSET 入り）で、机の面が z=0。このシミュレータも机の上面が z=0（BASE_DROP 0）。
カメラは机に対して合わせたいので、上のカメラの z は「FK の z − 実物の机の FK の高さ」にする。実物の机の高さは
d435i.json の desk_fk_m（無ければ 0.0。12/16 に実機で机を FK z=0 にそろえた）。
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
CALIB = Path(__file__).resolve().parents[2] / "local_assets" / "calib"
LINK6_TO_GRIP_POS = np.array([0.0, 0.0, 0.16621])  # URDF の j_gripper_end（link6 → gripper_end）
FLIP = np.diag([1.0, -1.0, -1.0])  # OpenCV の向き（z 前、y 下）→ MuJoCo のカメラの向き（-z 前、y 上）


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


LINK6_TO_GRIP_R = _rpy(3.1416, -1.5708, 0.0)


def load() -> dict:
    """{"overhead": {...}, "hand": {...}}。どちらも width, height, fx, fy, cx, cy, depth_scale_m と取り付け位置。"""
    cams = json.loads((ASSETS / "cameras.json").read_text(encoding="utf-8"))
    for key, fname in (("overhead", "d435i.json"), ("hand", "d405.json")):
        f = CALIB / fname
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            c = d.get("color", {})
            for k in ("width", "height", "fx", "fy", "cx", "cy"):
                if k in c:
                    cams[key][k] = c[k]
            if "depth_scale_m" in d:
                cams[key]["depth_scale_m"] = d["depth_scale_m"]
            if key == "overhead" and "T_base_cam" in d:
                T = np.array(d["T_base_cam"], dtype=float)
                T[2, 3] -= float(d.get("desk_fk_m", 0.0))
                cams[key]["T_base_cam"] = T.tolist()
    f = CALIB / "d405_handeye.json"
    if f.exists():
        cams["hand"]["T_grip_cam"] = json.loads(f.read_text(encoding="utf-8"))["T_grip_cam"]
    # 12/25: 当日の 2 台の実機（アーム1・アーム2）で、カメラの付いている所がちがう。選んだアームの値を最後に入れる
    # （それまでは local_assets/calib の校正ファイルがあると、そちらが勝ち、アーム1 を選んでも別の台の位置になっていた）
    from . import arms
    a = arms.get()
    cams["overhead"]["T_base_cam"] = [list(r) for r in a["T_base_cam"]]
    cams["hand"]["T_grip_cam"] = [list(r) for r in a["T_grip_cam"]]
    return cams


def K(cam: dict) -> tuple[float, float, float, float]:
    return cam["fx"], cam["fy"], cam["cx"], cam["cy"]


def _quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q.tolist()


def _intrinsics(c, cam: dict) -> None:
    pitch = 1e-5  # 画素の大きさ（どの値でも同じ絵になる。焦点距離と主点を画素で決めるために要る）
    w, h = cam["width"], cam["height"]
    c.sensor_size = [w * pitch, h * pitch]
    c.resolution = [w, h]
    c.focal_pixel = [cam["fx"], cam["fy"]]
    c.principal_pixel = [cam["cx"] - w / 2, h / 2 - cam["cy"]]  # MuJoCo は中心からのずれ（上向きが正）


def add(spec: mujoco.MjSpec, cams: dict, base_drop: float) -> None:
    """上のカメラを世界に、手のカメラを link6 に付ける。"""
    o = cams["overhead"]
    T = np.array(o["T_base_cam"], dtype=float)
    c = spec.worldbody.add_camera(name="overhead", pos=T[:3, 3].tolist(), quat=_quat(T[:3, :3] @ FLIP))
    _intrinsics(c, o)
    h = cams["hand"]
    G = np.array(h["T_grip_cam"], dtype=float)
    R = LINK6_TO_GRIP_R @ G[:3, :3] @ FLIP
    p = LINK6_TO_GRIP_POS + LINK6_TO_GRIP_R @ G[:3, 3]
    c = spec.body("link6").add_camera(name="hand", pos=p.tolist(), quat=_quat(R))
    _intrinsics(c, h)
    g = spec.visual.global_
    g.offwidth = max(g.offwidth, o["width"], h["width"])
    g.offheight = max(g.offheight, o["height"], h["height"])


def pose(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    """カメラの今の位置・姿勢（4x4、OpenCV の向き）。"""
    cid = model.camera(name).id
    T = np.eye(4)
    T[:3, :3] = data.cam_xmat[cid].reshape(3, 3) @ FLIP
    T[:3, 3] = data.cam_xpos[cid]
    return T


class Shooter:
    """カメラの絵を描く（描くのと同じスレッドで使う）。深度には、実物くらいのばらつきと量子化を足す。"""

    def __init__(self, model: mujoco.MjModel, cams: dict, seed: int = 0):
        self.cams = cams
        self.model = model
        self.rng = np.random.default_rng(seed)
        o = cams["overhead"]
        self.renderer = mujoco.Renderer(model, o["height"], o["width"])
        self.option = mujoco.MjvOption()
        self.option.geomgroup[2] = 0  # アルミフレームの形は描かない（visual.add_workcell の group 2）

    def shoot(self, data: mujoco.MjData, name: str, noise: bool = True):
        cam = self.cams[name]
        r = self.renderer
        if (r.height, r.width) != (cam["height"], cam["width"]):
            r.close()
            r = self.renderer = mujoco.Renderer(self.model, cam["height"], cam["width"])
        r.update_scene(data, camera=name, scene_option=self.option)
        color = r.render().copy()
        from . import arms
        g = arms.get().get("color_gain", {}).get(name)
        if g is not None and any(abs(v - 1.0) > 1e-6 for v in g):  # 台ごとの机の板・照明の色（12/25）
            color = np.clip(color.astype(np.float32) * np.asarray(g, dtype=np.float32), 0, 255).astype(np.uint8)
        r.enable_depth_rendering()
        r.update_scene(data, camera=name, scene_option=self.option)
        depth = r.render().astype(np.float64)
        r.disable_depth_rendering()
        depth[depth > 5.0] = 0.0
        if noise:  # D435i は 1m で ±2mm くらい、D405 は 20cm で ±0.2mm くらい
            sigma = (0.002 if name == "overhead" else 0.004) * depth ** 2 + 0.0002
            depth = depth + self.rng.normal(0.0, 1.0, depth.shape) * sigma
        q = cam["depth_scale_m"]
        depth = np.where(depth > 0, np.round(depth / q) * q, 0.0)
        return color, depth, pose(self.model, data, name)

    def close(self) -> None:
        self.renderer.close()
