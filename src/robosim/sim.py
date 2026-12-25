"""シミュレータ本体。

Sim が MuJoCo のモデルを持ち、参加者のプログラムに robot と scene を渡す。
MuJoCo と描画は必ず1本のスレッドから呼ぶ（OpenGL の文脈がスレッドに結び付くため）。
外から使うときは Sim.submit() を通す。
"""

from __future__ import annotations

import json
import atexit
import ctypes
import contextlib
import io
import os
import threading
import sys
import time
import traceback
import queue
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from . import cameras, looks, perception, visual
from .flow import build_flow, dwell_lines, judge_lines
from .trace import Trace
from .tasks import BOXES, KINDS, TASKS, Task, box_half, box_wall

ASSETS = Path(__file__).parent / "assets"
ARM_URDF = ASSETS / "rebot_b601_rs" / "ReBot_Arm_RS.urdf"

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
FINGER_JOINTS = ["gripper_joint1", "gripper_joint2"]
# 実機のドライバ設定（arm_pick_wide_trial.yaml）と同じ関節の範囲。URDF の範囲より狭い
JOINT_RANGE = np.array([
    [-2.60, 2.60], [-0.05, 2.60], [-0.05, 2.60], [-1.57, 0.60], [-1.40, 1.40], [-1.60, 1.60],  # j5 は 12/16 に ±1.40
])
IK_SEEDS = [
    np.array([0.0, 2.0, 1.0, 0.0, 0.0, 0.0]),
    np.array([0.0, 1.6, 0.8, -0.6, 0.0, 0.0]),
    np.array([0.0, 2.2, 1.6, 0.3, 0.0, 0.0]),
]
READY_POS = np.array([0.30, 0.0, 0.15])  # 開始時の手先の位置
GRIPPER_END_Z = 0.16621  # URDF の link6 → gripper_end
# 手先（つかむ点）: 実機の定義にそろえて gripper_end の 7.5mm 手前（12/16）。実機は机へのタッチで J_OFFSET を校正したので、
# 実機の FK の gripper_end が物理的な指先と一致する。シミュレータの指の形（URDF のメッシュ）も、先端は gripper_end の約 1mm 先
# （測った値: 手先から 7.5〜8.4mm）なので、実機とほぼ同じ。指の長さは実物でも確かめる
TCP_Z = GRIPPER_END_Z - 0.0075
TIP_Z = GRIPPER_END_Z  # 指先（パッドの下の端）

# 各リンクの質量 [kg] と重心 [m]（リンクの座標）。メーカーの URDF の値（link2 1.9641 など）より新しい、実機側の測定値
ARM_MASS = {
    "base_link": (1.1774, [2.87641888266442e-06, -0.000122302488725115, 0.0243376121934547]),
    "link1": (0.4655, [0.00817652280320541, 0.00122584211922395, 0.0331419658967293]),
    "link2": (1.552, [-0.117864812717456, -0.00342226413942967, -0.0271551938501484]),
    "link3": (1.252, [0.103427154487799, -0.0664137912104635, -0.0271068687716704]),
    "link4": (0.46, [0.0475544540775559, -0.0441113470158517, -0.0314111924918381]),
    "link5": (0.20120457182895, [0.0114400622356175, 4.7907739316217e-06, 0.0380487481818926]),
    "gripper_end": (0.65, [-0.112751692515958, 0.000128443070436966, -5.72602449749882e-06]),
    "gripper_left": (0.0752, [-0.00218008703135955, 0.0187090355934181, 0.00932188568692145]),
    "gripper_right": (0.0752, [0.00218008703135955, -0.018709035593418, 0.00932188568692151]),
}
FINGER_MAX = 0.0385  # 指1本の開き [m]。両方で 77mm（実機のソフト上限）
# 机の上面の、アームの土台の座標での高さ。12/16 まで 0.028（土台を 28mm 下げていた）。実機は肩の関節のゼロ点の補正
# （J_OFFSET、j2 +0.041 rad）を入れた FK で机の面が z=0 になったので、土台は下げない。プログラムの関節角は URDF の角度で、
# 実機のモーターの読みとの差（J_OFFSET）は実機側で吸収する
BASE_DROP = 0.0
# 実機のドライバと同じ関節の強さ（MIT 制御の kp・kd）と、トルクの上限
JOINT_KP = [50, 150, 150, 50, 50, 50]
JOINT_KD = [3, 10, 10, 5, 4, 4]
JOINT_TORQUE = [36, 36, 36, 14, 14, 14]
FINGER_KP = 15000.0  # 指の強さ [N/m] と力の上限 [N]（別マシンのツインと同じ考え方の値）
FINGER_FORCE = 25.0
RAD_TO_WIDTH = 0.0162  # 実機のグリッパは、モータ 1 rad で開き幅が 16.2mm 変わる
PITCH = 0.6  # 手先の傾き [rad]。0 で真下、大きいほど外向きに寝かせる
MIN_PITCH = 0.15  # これより起こすと、近くと遠くで関節の範囲を外れる
FINGER_TILT = 0.17  # 指を回したときに許す、指の傾きの sin（約10度）
CONTROL_EVERY = 5  # 何ステップごとに関節の目標を更新するか
FRAME_W, FRAME_H = 640, 480  # CPU で描く PC（LIBGL_ALWAYS_SOFTWARE）の画面の大きさ
VIEW_W, VIEW_H = 1280, 960  # GPU で描く PC の画面の大きさ。ROBOSIM_VIEW=幅x高さ で変えられる
CAM_VIEW_W, CAM_VIEW_H = 640, 360  # 画面に出す、上のカメラ・手のカメラの映像（実物と同じ 16:9）
CAM_VIEW_NAMES = ("overhead", "hand")
CATCH_UP = 0.3   # 画面の速さが実時間より遅れたとき、早送りで追いつく分の上限 [s]
DRAW_REST = 1.5  # 画面の絵を描いたら、かかった時間のこの倍は描かずに計算を進める（描くのが遅い PC で、計算が止まらないように）


def _view_size() -> tuple[int, int]:
    v = os.environ.get("ROBOSIM_VIEW")
    if v:
        w, h = (int(t) for t in v.lower().split("x"))
        return w, h
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE"):
        return FRAME_W, FRAME_H
    return VIEW_W, VIEW_H

# 安全のための制限（実機でも同じ値を使う想定）。12/16 箱を外側へ寄せたので広げた（前は x 0.15〜0.45、y ±0.30）
WORKSPACE = dict(x=(0.15, 0.50), y=(-0.38, 0.38), z=(0.008, 0.20))
MAX_SPEED = 0.12  # 手先の速さの上限 [m/s]（実機の関節の速さ 0.2 rad/s から決めた目安）
HOLD_SPEED = 0.06  # 物を持っているときの上限 [m/s]（実機は 0.1 rad/s）
HOVER_Z = 0.14  # 物の上で待つ高さ
TIME_LIMIT = 480.0  # 1回の実行で進められるシミュレーション時間 [s]
WALL_LIMIT = 600.0  # 1回の実行の実時間の上限 [s]
STALL_LIMIT = 20.0  # ロボットを動かさないまま、これだけ実時間がたったら止める [s]


class RobotError(Exception):
    """参加者のプログラムに伝えるエラー（範囲外の指定など）"""


class _Stop(BaseException):
    """時間切れ・中止でプログラムを止めるための内部用の例外"""


def _arm_note() -> str:
    from . import arms
    c = arms.chosen()
    return f"、{arms.ARMS[c]['label']}に合わせて動かした" if c else "、アームが選ばれていないのでアーム1に合わせて動かした（uv run robosim arm arm1 / arm2 で選ぶ）"


@dataclass
class RunResult:
    task: str
    seed: int
    ok: bool  # プログラムが最後まで走ったか
    score: dict
    sim_time: float
    log: str
    error: str | None
    objects: list[dict]
    filmstrip: bytes | None = None  # 途中の画像を並べた JPEG
    final_image: bytes | None = None
    rules: str = ""
    record: dict | None = None  # ルールの木と動きの記録（JSON にできる形。docs/記録の形式.md）
    record_path: str | None = None

    def summary(self) -> str:
        s = self.score
        lines = [
            f"課題: {self.task}（seed={self.seed}）" + _arm_note(),
            (f"結果: {s['text']}" if "text" in s else f"結果: {s['points']} 点（決まった物 {s['count']} 個 − ほかの物 {s['wrong_count']} 個）" if "points" in s
             else f"結果: 箱に入った数 {s['count']} 個（{s['total']} 個中）" if "count" in s
             else f"結果: {s['total']} 個中 {s['correct']} 個が正しい場所" + ("（全部できた）" if s["success"] else "")),
            f"シミュレーション時間: {self.sim_time:.1f} 秒",
        ]
        if s["wrong_box"]:
            lines.append(("箱に入れた、決まっていない物（1 個 -1 点）: " if "points" in s else "違う箱に入った: ") + ", ".join(s["wrong_box"]))
        if s["not_in_box"] and "count" not in s and "text" not in s:  # 数える課題では、どれが残ったかは言わない（実機と同じく見て確かめる）
            lines.append("箱に入っていない: " + ", ".join(s["not_in_box"]))
        if "count" not in s and "text" not in s:
            from .feedback import reflect

            lines.append(reflect(s, self.error, (self.record or {}).get("tree"), sim_time=self.sim_time))
        if self.rules:
            lines.append("呼ばれたルール（×は回数）:\n" + self.rules)
        if self.error:
            lines.append("エラー:\n" + self.error)
        if self.log.strip():
            lines.append("プログラムの出力:\n" + self.log.strip())
        return "\n".join(lines)


@dataclass
class Status:
    task: str = ""
    seed: int = 0
    running: bool = False
    sim_time: float = 0.0
    score: dict = field(default_factory=dict)
    message: str = "待機中"
    log_tail: str = ""
    trace: dict = field(default_factory=dict)
    flow: list = field(default_factory=list)
    code: str = ""
    file: str = ""  # 走らせたプログラムのファイル名（画面から保存するときの名前）


class Sim:
    def __init__(self, speed: float = 2.0):
        self.speed = speed  # 実時間の何倍で進めるか。0 なら待たずに最速
        self._jobs: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="sim", daemon=True)
        self._thread.start()
        self._renderer: mujoco.Renderer | None = None
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.task: Task | None = None
        self.seed = 0
        self.items: list[str] = []
        self.status = Status()
        self.latest_jpeg: bytes | None = None
        self.frame_id = 0
        # 画面に出すカメラの映像（名前 → JPEG）。見ている人がいるカメラだけ、少しゆっくり描く
        self.cam_jpeg: dict[str, bytes] = {}
        self.cam_frame_id: dict[str, int] = {}
        self.cam_wanted: dict[str, float] = {}
        self._cam_renderer: mujoco.Renderer | None = None
        self._pace_t0 = 0.0  # 画面の速さをそろえるための、始まりの時刻
        self._spare = False  # 計算が実時間より先に進んでいるか
        self._draw_next = 0.0  # 次に画面の絵を描いてよい時刻
        self._draw_turn = 0
        self._drew_main = False
        self._cancel = threading.Event()
        self._closed = False
        self.trace = Trace()
        atexit.register(self.close)
        self._log = io.StringIO()
        self._strip: list[np.ndarray] = []
        self._shooter = None
        self._measured = {}
        # お菓子の位置の知り方: "camera"（上のカメラで測り、つかむ直前に手のカメラで測り直す）か "truth"（シミュレータの正解）
        self.perception = os.environ.get("ROBOSIM_PERCEPTION", "camera")
        self._cam = mujoco.MjvCamera()
        self._cam.lookat[:] = [0.22, 0.0, 0.12]
        self._cam.distance = 1.15
        self._cam.azimuth = 160
        self._cam.elevation = -40

    # ---- 外から呼ぶ入口（どのスレッドからでもよい） ----

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            fut, fn, args, kwargs = job
            try:
                fut.set_result(fn(*args, **kwargs))
            except BaseException as e:
                fut.set_exception(e)

    def submit(self, fn, *args, **kwargs) -> Future:
        fut: Future = Future()
        self._jobs.put((fut, fn, args, kwargs))
        return fut

    def reset(self, task: str = "collect_real", seed: int = 0) -> list[dict]:
        return self.submit(self._reset, task, seed).result()

    def run_file(self, path: str | Path, task: str | None = None, seed: int | None = None) -> RunResult:
        code = Path(path).read_text(encoding="utf-8")
        return self.submit(self._run, code, str(path), task, seed).result()

    def run_code(self, code: str, task: str | None = None, seed: int | None = None) -> RunResult:
        return self.submit(self._run, code, "<program>", task, seed).result()

    def snapshot(self, azimuth: float | None = None, elevation: float | None = None,
                 distance: float | None = None) -> bytes:
        return self.submit(self._snapshot, azimuth, elevation, distance).result()

    def cancel(self) -> None:
        self._cancel.set()

    def close(self) -> None:
        """描画の後片付けを、作ったのと同じスレッドで行ってから止める。"""
        if self._closed:
            return
        self._closed = True
        self._cancel.set()

        def _close():
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
            if self._cam_renderer is not None:
                self._cam_renderer.close()
                self._cam_renderer = None
            if self._shooter is not None:
                self._shooter.close()
                self._shooter = None

        try:
            self.submit(_close).result(timeout=5)
        except Exception:
            pass
        self._jobs.put(None)

    # ---- ここから下はシミュレータのスレッドの中だけで呼ぶ ----

    def _build(self, task: Task, seed: int) -> None:
        if not ARM_URDF.exists():
            raise RuntimeError("アームのモデルがまだ入っていません。先に `uv run robosim setup` を一度実行してください")
        spec = mujoco.MjSpec.from_file(str(ARM_URDF))
        spec.option.timestep = 0.002
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.noslip_iterations = 10  # 入れないと軽い物が指から抜ける（12/25: 3 回ではチロルが運ぶ途中で 8 回中 3 回落ちた。10 回で 0 回）
        self._view_w, self._view_h = _view_size()
        spec.visual.global_.offwidth = max(self._view_w, CAM_VIEW_W)
        spec.visual.global_.offheight = max(self._view_h, CAM_VIEW_H)
        spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
        spec.visual.headlight.specular = [0.1, 0.1, 0.1]
        spec.visual.quality.shadowsize = 4096
        spec.visual.quality.offsamples = 4
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.93, 0.94, 0.96], rgb2=[0.72, 0.75, 0.8], width=256, height=1536)

        self._dm_shape(spec)
        world = spec.worldbody
        world.add_light(pos=[0.1, -0.4, 1.4], dir=[0.15, 0.3, -1], diffuse=[0.7, 0.7, 0.68], castshadow=True)
        world.add_light(pos=[0.6, 0.5, 1.0], dir=[-0.3, -0.4, -1], diffuse=[0.25, 0.25, 0.27], castshadow=False)
        looks.add_material(spec, "table", looks.wood_image(), texrepeat=[2, 2], texuniform=True,
                           reflectance=0.06, specular=0.25, shininess=0.4)

        # 当たり判定: アーム（bit 2）は机・箱・物とぶつかるが、アームどうしはぶつからない。
        # 机・箱・物は contype 1 / conaffinity 3（この後で足す geom の既定値を変える）
        for geom in spec.geoms:
            is_collision = bool(geom.contype or geom.conaffinity)
            finger_whole = geom.meshname in ("gripper_left", "gripper_right")  # レールまで含む形で、凸包が反対側へはみ出す
            finger_tip = geom.meshname in ("pla_left", "pla_right")
            if is_collision:
                geom.group = 3  # URDF の当たり判定用の形は描かない
            if (is_collision and not finger_whole) or finger_tip:
                geom.contype, geom.conaffinity = 2, 0
            else:
                geom.contype, geom.conaffinity = 0, 0
        visual.coffee_arm(spec)  # アームの描く形と色をコーヒーロボットの実物にそろえる（形があれば）
        # 土台を机の上面より BASE_DROP だけ下げる（プログラムから見た z=0 は机の上面）
        for geom in world.geoms:
            geom.pos = [geom.pos[0], geom.pos[1], geom.pos[2] - BASE_DROP]
        link1 = spec.body("link1")
        link1.pos = [link1.pos[0], link1.pos[1], link1.pos[2] - BASE_DROP]
        spec.default.geom.contype = 1
        spec.default.geom.conaffinity = 3
        # コーヒーロボットの作業台（合板・床・アルミフレーム）があればそれを机に。無ければ今までの机（木目の平面）
        if not visual.add_workcell(spec, BASE_DROP, friction=[0.6, 0.005, 0.0001]):
            world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.05], material="table",
                           friction=[0.6, 0.005, 0.0001])
        for body in spec.bodies:
            if body.name.startswith(("link", "gripper")):
                body.gravcomp = 1.0
        self._setup_arm(spec)
        self.cams = cameras.load()
        cameras.add(spec, self.cams, BASE_DROP)  # 上の D435i と手の D405（仮想カメラ）
        rng = np.random.default_rng(seed)
        self.items = task.build(spec, rng)

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        m = self.model
        self._arm_q = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self._arm_v = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self._arm_u = np.array([m.actuator(j).id for j in ARM_JOINTS])
        self._arm_lo, self._arm_hi = JOINT_RANGE[:, 0].copy(), JOINT_RANGE[:, 1].copy()
        self._fin_q = np.array([m.joint(j).qposadr[0] for j in FINGER_JOINTS])
        self._fin_u = np.array([m.actuator(j).id for j in FINGER_JOINTS])
        self._tcp = m.site("tcp").id
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = mujoco.Renderer(m, self._view_h, self._view_w)
        if self._cam_renderer is not None:
            self._cam_renderer.close()
        self._cam_renderer = mujoco.Renderer(m, CAM_VIEW_H, CAM_VIEW_W)
        self.cam_jpeg = {}
        if self._shooter is not None:
            self._shooter.close()
        self._shooter = cameras.Shooter(m, self.cams, seed)
        self._measured: dict[str, dict] = {}  # scene.objects() でカメラで測った物（名前 → 位置・向き・種類）

    @staticmethod
    def _dm_shape(spec: mujoco.MjSpec) -> None:
        """アーム2（DM）のとき、土台と腕の形を DM のものに替える。手先は RS のまま（実機の写真で、アーム1 と同じグリッパが付いている）。"""
        from . import arms
        table = ARM_URDF.parent / "dm_parts.json"
        if not arms.get().get("dm_shape") or not table.exists():
            return
        for geom in list(spec.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH and not geom.parent.name.startswith("gripper"):
                spec.delete(geom)
        for part in json.loads(table.read_text(encoding="utf-8")):
            if part["body"].startswith("gripper"):
                continue
            name = part["file"].rsplit(".", 1)[0]
            mesh = spec.add_mesh(name=name, file=part["file"])
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            hit = int(part["hit"])
            spec.body(part["body"]).add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, rgba=part["rgba"],
                                             contype=hit, conaffinity=hit, mass=0.0, group=1)

    @staticmethod
    def _setup_arm(spec: mujoco.MjSpec) -> None:
        """URDF に無いもの（モータ、指のパッド、手先の基準点）を足す。"""
        from . import arms
        for body, comps in arms.get().get("link_pos", {}).items():  # 12/25: アーム2（DM）は腕の長さが違う
            b = spec.body(body)
            pos = list(b.pos)
            for i, v in comps.items():
                pos[i] = v
            b.pos = pos
        tcp_z = float(spec.body("gripper_end").pos[2]) - 0.0075  # 手先は gripper_end の 7.5mm 手前（RS では TCP_Z）
        # 質量と重心は、実機（コーヒーロボット）で使っている新しい測定値に合わせる。
        # 慣性の値はメーカーの URDF のまま（両方で同じ）
        for link, (mass, com) in ARM_MASS.items():
            spec.body(link).mass = mass
            spec.body(link).ipos = com

        def position_actuator(joint: str, kp: float, kv: float, lo: float, hi: float, force: float) -> None:
            a = spec.add_actuator(name=joint, target=joint)
            a.trntype = mujoco.mjtTrn.mjTRN_JOINT
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            a.gainprm[0] = kp
            a.biasprm[1] = -kp
            a.biasprm[2] = -kv
            a.ctrlrange = [lo, hi]
            a.ctrllimited = True
            a.forcerange = [-force, force]
            a.forcelimited = True

        for name, (lo, hi), kp, kd, force in zip(ARM_JOINTS, JOINT_RANGE, JOINT_KP, JOINT_KD, JOINT_TORQUE):
            joint = spec.joint(name)
            joint.armature = 0.02
            joint.frictionloss = 0.05
            joint.damping = [kd, 0, 0]
            joint.range = [lo, hi]
            position_actuator(name, kp, 0.0, lo, hi, force)

        link6 = spec.body("link6")
        link6.add_site(name="tcp", pos=[0, 0, tcp_z], size=[0.004, 0.004, 0.004], rgba=[1, 0, 0, 0.6])
        # 指のパッド。指の体の座標は URDF の向きのままなので、link6 から見た位置を指の座標に直して置く
        probe = spec.copy().compile()
        data = mujoco.MjData(probe)
        mujoco.mj_forward(probe, data)
        b6 = probe.body("link6").id
        o6, r6 = data.xpos[b6], data.xmat[b6].reshape(3, 3)
        for joint_name, body_name, sign in (("gripper_joint1", "gripper_left", 1.0), ("gripper_joint2", "gripper_right", -1.0)):
            joint = spec.joint(joint_name)
            joint.armature = 0.01
            joint.damping = [20.0, 0, 0]
            position_actuator(joint_name, FINGER_KP, 0.0, 0.0, FINGER_MAX, FINGER_FORCE)
            bid = probe.body(body_name).id
            ob, rb = data.xpos[bid], data.xmat[bid].reshape(3, 3)
            center = o6 + r6 @ np.array([0.0, sign * 0.004, tcp_z])
            # パッドの中心が手先（gripper_end の 7.5mm 手前）、下の端が gripper_end。内側の面が y=0
            # （12/16 まで中心が link6 から 0.1637 で、指のメッシュより約 4mm 先まで出ていた）
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (rb.T @ r6).flatten())
            spec.body(body_name).add_geom(
                name=f"pad_{body_name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.013, 0.004, 0.0075],
                pos=list(rb.T @ (center - ob)), quat=list(quat),
                rgba=[0.1, 0.1, 0.1, 0.0], friction=[1.2, 0.01, 0.001], mass=0.0, condim=4,
                contype=2, conaffinity=0,
            )

    def _reset(self, task: str, seed: int) -> list[dict]:
        if task not in TASKS:
            raise RobotError(f"課題 {task!r} はありません。使える課題: {', '.join(TASKS)}")
        self.task, self.seed = TASKS[task], int(seed)
        self._build(self.task, self.seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self._arm_q] = IK_SEEDS[0]
        mujoco.mj_forward(m, d)
        self._yaw = None
        self._pitch = None  # 低レベルモードで手先の傾きを指定したとき [rad]（None なら tool_pitch で決める）
        q, err = self._ik_any(READY_POS, self._tool_quat(READY_POS, None))
        if err > 1e-3:
            raise RuntimeError(f"開始の姿勢を作れませんでした（誤差 {err:.4f}）")
        self._q_cmd = q
        d.qpos[self._arm_q] = q
        d.qpos[self._fin_q] = FINGER_MAX
        d.ctrl[self._arm_u] = q
        d.ctrl[self._fin_u] = FINGER_MAX
        mujoco.mj_forward(m, d)
        self._pos_cmd = READY_POS.copy()
        self._t0_wall = self._pace_t0 = time.perf_counter()
        self._t0_epoch = time.time()
        self._last_frame_wall = 0.0
        self._next_strip = 0.0
        self._strip = []
        self.place_count = {}
        self.held_kind = None
        self.grip_contact = False
        self._cancel.clear()
        for _ in range(250):  # 物を落ち着かせる
            mujoco.mj_step(m, d)
        d.time = 0.0
        self.status = Status(task=task, seed=self.seed, message="リセットしました", score=self._score())
        self._push_frame(force=True)
        return self.objects()

    # ---- 逆運動学 ----

    @staticmethod
    def tool_pitch(pos, yaw: float | None) -> float:
        """手先の傾き [rad]。指を向ける向きがアームから見て横向きから外れるほど、真下に近づける。

        傾けたまま指を回すと、片方の指が下がって机に当たる。指の傾きが FINGER_TILT 以内に収まるように起こす。
        """
        if yaw is None:
            return PITCH
        s = abs(np.sin(yaw - np.arctan2(pos[1], pos[0])))
        if s < 1e-6:
            return PITCH
        return float(np.clip(np.arcsin(min(1.0, FINGER_TILT / s)), MIN_PITCH, PITCH))

    @staticmethod
    def _tool_quat(pos, yaw: float | None, pitch: float | None = None) -> np.ndarray:
        """手先の向き。接近する向きは真下から tool_pitch だけ外側へ傾ける。

        yaw は真上から見た、指ではさむ物の長い辺の向き [rad]（0 で x の向き。指は y の向きに開く）。
        None ならアームから見て横向きに開く（いちばん楽な向き）。
        """
        phi = float(np.arctan2(pos[1], pos[0]))
        pitch = Sim.tool_pitch(pos, yaw) if pitch is None else float(pitch)
        approach = np.array([np.sin(pitch) * np.cos(phi), np.sin(pitch) * np.sin(phi), -np.cos(pitch)])
        psi = phi if yaw is None else yaw
        close = np.array([np.sin(psi), -np.cos(psi), 0.0])
        if close[0] * np.sin(phi) - close[1] * np.cos(phi) < 0:  # 指は左右対称なので、手首を回す量が少ない側を選ぶ
            close = -close
        close -= approach * (close @ approach)
        close /= np.linalg.norm(close)
        rot = np.column_stack([np.cross(close, approach), close, approach])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        return quat

    def _ik_any(self, pos, quat):
        best = (None, np.inf)
        for seed in IK_SEEDS:
            q, err = self._ik(seed, np.asarray(pos, dtype=float), quat, iters=400)
            if err < best[1]:
                best = (q, err)
            if err < 1e-3:
                break
        return best

    def _ik(self, q0: np.ndarray, pos: np.ndarray, quat: np.ndarray, iters: int = 4):
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        q = np.array(q0, dtype=float)
        jac = np.zeros((6, m.nv))
        err = np.zeros(6)
        cur, neg, dq = np.zeros(4), np.zeros(4), np.zeros(4)
        norm = np.inf
        for _ in range(iters):
            d.qpos[self._arm_q] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err[:3] = pos - d.site_xpos[self._tcp]
            mujoco.mju_mat2Quat(cur, d.site_xmat[self._tcp])
            mujoco.mju_negQuat(neg, cur)
            mujoco.mju_mulQuat(dq, quat, neg)
            mujoco.mju_quat2Vel(err[3:], dq, 1.0)
            norm = float(np.linalg.norm(err[:3]) + 0.1 * np.linalg.norm(err[3:]))
            if norm < 1e-4:
                break
            mujoco.mj_jacSite(m, d, jac[:3], jac[3:], self._tcp)
            J = jac[:, self._arm_v]
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            big = np.max(np.abs(step))
            if big > 0.2:
                step *= 0.2 / big
            q = np.clip(q + step, self._arm_lo, self._arm_hi)
        return q, norm

    # ---- 時間を進める ----

    def _advance(self, seconds: float, target_pos=None, start_pos=None) -> None:
        m, d = self.model, self.data
        n = max(1, int(round(seconds / m.opt.timestep)))
        for i in range(n):
            if i % CONTROL_EVERY == 0 and target_pos is not None:
                a = min(1.0, (i + CONTROL_EVERY) / n)
                a = a * a * (3 - 2 * a)  # なめらかに加速・減速
                self._pos_cmd = start_pos + a * (target_pos - start_pos)
                quat = self._tool_quat(self._pos_cmd, self._yaw, self._pitch)
                self._q_cmd, _ = self._ik(self._q_cmd, self._pos_cmd, quat)
                d.ctrl[self._arm_u] = self._q_cmd
            mujoco.mj_step(m, d)
            if i % 8 == 0:
                self._tick()

    def _tick(self) -> None:
        d = self.data
        if self._cancel.is_set():
            raise _Stop("中止されました")
        limit = self.task.extra.get("time_limit", TIME_LIMIT) if self.task else TIME_LIMIT
        if d.time > limit and not getattr(self, "_finishing", False):
            if self.task and self.task.extra.get("timed"):
                raise _Stop(f"時間切れ（{limit:.0f} 秒）。" + ("ここまでに箱に入った数を数えます" if self.task.extra.get("boxes") else "ここまでに積めた段を数えます"))
            raise _Stop(f"シミュレーション時間が {limit:.0f} 秒を超えたので止めました")
        wall = time.perf_counter() - self._t0_wall
        if wall > WALL_LIMIT and not getattr(self, "_finishing", False):
            raise _Stop(f"実行に {WALL_LIMIT:.0f} 秒以上かかったので止めました")
        if self.speed > 0:
            # 速さをそろえる。写真を撮る計算などで遅れても、早送りで追いつくのは CATCH_UP 秒ぶんまで
            now = time.perf_counter()
            ahead = d.time / self.speed - (now - self._pace_t0)
            if ahead < -CATCH_UP:
                self._pace_t0 = now - d.time / self.speed - CATCH_UP
            self._spare = ahead > 0
            if ahead > 0:
                time.sleep(min(ahead, 0.05))
        self.status.sim_time = float(d.time)
        if d.time >= self._next_strip:
            self._next_strip = d.time + 1.0
            self.status.score = self._score()
            self._push_frame(force=True, cams=False)
            self._strip.append(self._last_image)
            return
        if self.speed > 0:  # 最速で回すときは、途中の画面を描かない
            self._push_frame()

    # ---- 描画 ----

    def _render(self, cam=None) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=cam or self._cam)
        return self._renderer.render().copy()

    @staticmethod
    def _jpeg(img: np.ndarray, quality: int = 80) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def _push_frame(self, force: bool = False, cams: bool = True) -> None:
        """画面の絵を描く。force なら必ず全体の絵を描き、cams も付いていればカメラの映像も両方描く。
        そうでなければ、描く時間が全体の 4 割くらいに収まるように休みながら、全体とカメラを交代で描く。"""
        now = time.perf_counter()
        if not force:
            if now < self._draw_next or now - self._last_frame_wall < 1 / 15:
                return
        if not force and self._drew_main and self._push_cam():
            self._drew_main = False
        else:
            self._push_main()
            self._drew_main = True
        if force and cams:
            for n in CAM_VIEW_NAMES:
                self._draw_cam(n)
        self._last_frame_wall = now
        end = time.perf_counter()
        self._draw_next = end + (0.3 if self._spare else DRAW_REST) * (end - now)  # 計算に余裕があれば、休まず細かく描く

    def _push_main(self) -> None:
        self._last_image = self._render()
        self.latest_jpeg = self._jpeg(self._last_image, quality=90)
        self.frame_id += 1

    def _push_cam(self) -> bool:
        """上のカメラ・手のカメラのうち、画面で見ている人がいる方を 1 つ、交代で描く。いなければ False。"""
        now = time.perf_counter()
        names = [n for n in CAM_VIEW_NAMES if now - self.cam_wanted.get(n, -1e9) < 3.0]
        self._draw_turn += 1
        return bool(names) and self._draw_cam(names[self._draw_turn % len(names)])

    def _draw_cam(self, name: str) -> bool:
        if self._cam_renderer is None or self._shooter is None:
            return False
        try:
            self._cam_renderer.update_scene(self.data, camera=name, scene_option=self._shooter.option)
        except Exception:
            return False  # このカメラが無い場面
        img = self._cam_renderer.render()
        gain = getattr(self._shooter, "view_gain", lambda _n: None)(name)
        if gain is not None:  # プログラムに渡る写真と同じ色にする
            img = np.clip(img * gain, 0, 255).astype(np.uint8)
        self.cam_jpeg[name] = self._jpeg(img, quality=85)
        self.cam_frame_id[name] = self.cam_frame_id.get(name, 0) + 1
        return True

    def _snapshot(self, azimuth, elevation, distance) -> bytes:
        if self.model is None:
            self._reset("collect_real", 0)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = self._cam.lookat
        cam.azimuth = self._cam.azimuth if azimuth is None else azimuth
        cam.elevation = self._cam.elevation if elevation is None else elevation
        cam.distance = self._cam.distance if distance is None else distance
        img = self._render(cam)
        if img.shape[1] > 960:  # 道具 screenshot で返す絵は、読みやすい大きさに縮める
            h = round(img.shape[0] * 960 / img.shape[1])
            img = np.asarray(Image.fromarray(img).resize((960, h), Image.LANCZOS))
        return self._jpeg(img, quality=85)

    def _filmstrip(self, n: int = 6) -> bytes | None:
        if not self._strip:
            return None
        idx = np.unique(np.linspace(0, len(self._strip) - 1, min(n, len(self._strip))).round().astype(int))
        frames = [Image.fromarray(self._strip[i]).resize((320, 240)) for i in idx]
        cols = 3
        rows = (len(frames) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 320, rows * 240), "white")
        for k, f in enumerate(frames):
            sheet.paste(f, ((k % cols) * 320, (k // cols) * 240))
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=80)
        return buf.getvalue()

    # ---- 場面の情報 ----

    def position(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def tcp_position(self) -> np.ndarray:
        return self.data.site_xpos[self._tcp].copy()

    def gripper_width(self) -> float:
        return float(np.sum(self.data.qpos[self._fin_q]))

    def box_of(self, name: str) -> str | None:
        p = self.position(name)
        for box in (self.task.boxes if self.task else BOXES):
            b = BOXES[box]
            hx, hy = box_half(box)
            if (abs(p[0] - b["pos"][0]) < hx and abs(p[1] - b["pos"][1]) < hy
                    and p[2] < 0.10):
                return box
        return None

    def angle_of(self, name: str) -> float:
        """真上から見た、物の長い辺の向き [度]（-90 〜 90）。この角度でつかむと、短い辺をはさむ。"""
        rot = self.data.body(name).xmat.reshape(3, 3)
        deg = float(np.rad2deg(np.arctan2(rot[1, 0], rot[0, 0])))
        return (deg + 90.0) % 180.0 - 90.0

    def objects(self) -> list[dict]:
        out = []
        for name in self.items:
            kind = name.rsplit("_", 1)[0]
            p = self.position(name)
            out.append(dict(
                name=name, kind=kind, label=KINDS[kind]["label"],
                position=[round(float(v), 3) for v in p], angle=round(self.angle_of(name)), in_box=self.box_of(name),
            ))
        return out

    # ---- カメラで測る ----

    def kind_sizes(self) -> dict[str, list[float]]:
        """この課題に出てくる種類の、寝かせたときの大きさ [長さ, 幅, 高さ] mm。"""
        out = {}
        for kind in sorted({n.rsplit("_", 1)[0] for n in self.items}):
            k = KINDS[kind]
            if k.get("shape") == "cylinder":
                out[kind] = [2000 * k["size"][1], 2000 * k["size"][0], 2000 * k["size"][0]]
            else:
                out[kind] = [2000 * v for v in k["size"]]
        return out

    def fixtures(self) -> tuple[list, list]:
        """測るときに除く所: 箱（壁とふち）と、アームの台座の下の板。"""
        boxes = [(BOXES[n]["pos"][0], BOXES[n]["pos"][1], *box_half(n)) for n in (self.task.boxes if self.task else BOXES)]
        return boxes, [(0.0, 0.0, 0.08, 0.11)]

    def measure_objects(self) -> list[dict]:
        """上のカメラで 1 枚撮って、机の上のお菓子を測る。名前は種類ごとに手前から kind_0, kind_1, ...。"""
        color, depth, T = self._shooter.shoot(self.data, "overhead")
        boxes, solid = self.fixtures()
        found = perception.detect(color, depth, cameras.K(self.cams["overhead"]), T, 0.0, kinds=self.kind_sizes(),
                                  boxes=boxes, solid=solid)
        self._measured = {}
        count: dict[str, int] = {}
        out = []
        for f in found:
            k = f["kind"]
            name = f"{k}_{count.get(k, 0)}"
            count[k] = count.get(k, 0) + 1
            self._measured[name] = f
            x, y, z = f["position"]
            in_box = None
            for b in (self.task.boxes if self.task else BOXES):
                hx, hy = box_half(b)
                if abs(x - BOXES[b]["pos"][0]) < hx and abs(y - BOXES[b]["pos"][1]) < hy:
                    in_box = b
            out.append(dict(name=name, kind=k, label=KINDS[k]["label"], position=[round(float(v), 3) for v in (x, y, z)],
                            angle=round(f["angle_deg"]), in_box=in_box))
        return out

    def overhead_after(self):
        """走り終わったあとの上のカメラの 1 枚（腕が写らないよう、描くときだけ腕を手前上の姿勢にする。物理は動かさない）。"""
        q0 = self.data.qpos.copy()
        try:
            q, _ = self._ik_any(np.array([0.15, 0.0, 0.19]), self._tool_quat(np.array([0.15, 0.0, 0.19]), None))
            self.data.qpos[self._arm_q] = q
            mujoco.mj_forward(self.model, self.data)
            return self._shooter.shoot(self.data, "overhead")
        finally:
            self.data.qpos[:] = q0
            mujoco.mj_forward(self.model, self.data)

    def boxes(self) -> list[dict]:
        return [
            dict(name=n, label=b["label"], position=[b["pos"][0], b["pos"][1], 0.0],
                 inner_size=[2 * box_half(n)[0], 2 * box_half(n)[1]], wall_height=box_wall(n))
            for n, b in BOXES.items() if not self.task or n in self.task.boxes
        ]

    def _release_and_back(self) -> None:
        """走り終わったら、手を開いて真上へ逃がす（実機も、採点の前に手を開いて離れる）。"""
        try:
            self._cancel.clear()
            self.data.ctrl[self._fin_u] = FINGER_MAX
            self.grip_contact = False
            self._advance(0.6)
            p = self._pos_cmd.copy()
            up = p.copy()
            up[2] = min(max(p[2] + 0.08, 0.20), 0.25)
            q, err = self._ik_any(up, self._tool_quat(up, self._yaw, self._pitch))
            if err < 5e-3:
                self._advance(max(float(np.linalg.norm(up - p)) / 0.05, 0.6), target_pos=up, start_pos=p)
        except _Stop:
            pass

    def _score(self) -> dict:
        if hasattr(self.task, "measure"):  # 箱に入れるのではない課題（tower）
            return self.task.measure(self)
        return self.task.score({n: self.box_of(n) for n in self.items})

    # ---- 参加者のプログラムを走らせる ----

    def _run(self, code: str, label: str, task: str | None, seed: int | None) -> RunResult:
        from .api import Robot, Scene  # 循環を避けるためここで読む

        task = task or (self.task.name if self.task else "collect_real")
        seed = self.seed if seed is None else int(seed)
        self._reset(task, seed)
        self._log = io.StringIO()
        self.status.running = True
        self.status.message = "実行中"
        self.trace = Trace(clock=lambda: self.data.time, on_change=self._trace_changed, filename=label)
        self.status.flow = build_flow(code)
        self.status.code = code
        self.status.file = Path(label).name if label.endswith(".py") else "program.py"
        dwell = dwell_lines(self.status.flow)
        judge = judge_lines(self.status.flow)

        def after_action():
            if self.speed > 0 and self.trace.lines and self.trace.lines[-1] in judge:
                self.trace.judging = True
                self._trace_changed()
                pause = 0.7 / max(self.speed, 1.0)
                time.sleep(pause)
                self._t0_wall += pause
                self._pace_t0 += pause
                self.trace.judging = False

        self.trace.after_action = after_action

        def on_line(frame, event, arg):
            if event == "line":
                self.trace.on_line(frame)
                if frame.f_lineno in dwell:  # 一瞬で過ぎる所は、見えるように少し止める（シミュレーションの時間は進めない）
                    pause = 0.7 / max(self.speed, 1.0)
                    time.sleep(pause)
                    self._t0_wall += pause
                    self._pace_t0 += pause
            return on_line

        def on_call(frame, event, arg):
            return on_line if frame.f_code.co_filename == label else None
        self._trace_changed()
        done = threading.Event()
        threading.Thread(target=self._watch, args=(threading.get_ident(), done), name="watch", daemon=True).start()
        robot = Robot(self)
        env = {"robot": robot, "scene": Scene(self, robot), "rule": self.trace.rule, "loop": self.trace.loop, "np": np,
               "__name__": "__main__"}
        error = None
        ok = False
        try:
            with contextlib.redirect_stdout(self._log), contextlib.redirect_stderr(self._log):
                if self.speed > 0:  # 最速で回すとき（採点）は行を追わない
                    sys.settrace(on_call)
                try:
                    exec(compile(code, label, "exec"), env)
                finally:
                    done.set()
                    sys.settrace(None)
            ok = True
        except _Stop as e:
            error = str(e) or self._stop_reason
        except BaseException as e:  # 参加者のプログラムのどんな失敗も結果として返す
            tb = traceback.extract_tb(e.__traceback__)
            lines = [f"  {label} の {f.lineno} 行目: {f.line}" for f in tb if f.filename == label]
            error = f"{type(e).__name__}: {e}\n" + "\n".join(lines)
        if ok and not self.trace.defined:
            ok = False
            error = "ルールが1つもありません。@rule(\"名前\", \"説明\") を付けた関数でルールを書いてください"
        self.trace.finish(ok)
        try:
            self._cancel.clear()
            self._pace_t0 = self._t0_wall = time.perf_counter() - self.data.time / self.speed if self.speed > 0 else time.perf_counter()
            self._settle(self.task.extra.get("settle", 0.5))  # tower は、放した後も立っているかを見る
        except _Stop:
            pass
        score = self._score()
        self._strip.append(self._render())
        self._push_frame(force=True)
        self.status.running = False
        self.status.score = score
        self.status.message = (f"終了: {score['text']}" if "text" in score else f"終了: 箱に {score['count']} 個" if "count" in score else f"終了: {score['correct']} / {score['total']}") + ("（エラーあり）" if error else "")
        self.status.log_tail = (self._log.getvalue()[-1500:] + ("\n" + error if error else "")).strip()
        record = self.trace.record(source="sim", program=label, task=task, seed=seed, ok=ok, error=error, score=score,
                                   sim_time=round(float(self.data.time), 2), perception=self.perception,
                                   started=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self._t0_epoch)))
        record_path = None
        try:  # outputs/runs/ に残す（git には入らない）
            import json
            out = Path.cwd() / "outputs" / "runs"
            out.mkdir(parents=True, exist_ok=True)
            f = out / f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(self._t0_epoch))}_{task}_{seed}.json"
            f.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            record_path = str(f)
        except OSError:
            pass
        return RunResult(
            task=task, seed=seed, ok=ok, score=score, sim_time=float(self.data.time),
            log=self._log.getvalue()[-4000:], error=error, objects=self.objects(),
            filmstrip=self._filmstrip(), final_image=self.latest_jpeg, rules=self.trace.text_tree(),
            record=record, record_path=record_path,
        )

    def _watch(self, thread_id: int, done: threading.Event) -> None:
        """プログラムが、ロボットを動かさないまま回り続けていないかを見張る（while True: の書き間違いなど）。

        シミュレーションの時間が進まないまま STALL_LIMIT たったら、プログラムの中に例外を起こして止める。
        """
        self._stop_reason = ""
        last, since = -1.0, time.perf_counter()
        while not done.wait(1.0):
            now = float(self.data.time)
            if now != last:
                last, since = now, time.perf_counter()
            elif time.perf_counter() - since > STALL_LIMIT:
                self._stop_reason = (f"ロボットを動かさないまま {STALL_LIMIT:.0f} 秒たったので止めました。"
                                     "終わらないくり返し（while など）が無いか確かめてください")
                if not done.is_set():
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), ctypes.py_object(_Stop))
                return

    def _trace_changed(self) -> None:
        self.status.trace = self.trace.view()

    def _settle(self, seconds: float) -> None:
        self._advance(seconds)
