"""イベント（12/26）の参加者が使える命令を、基本の動きだけにする。

- 出来合いの robot.pick・robot.place・robot.look_closer は使えない（つかむ・置く・近くで見直すは、参加者が組み立てる）
- 代わりに robot.hand_camera() で、手のカメラの写真を 1 枚撮れる（色・深さ・カメラの中身の値・カメラの位置と向き）
- 実機のプログラム（運営の realrun）にも同じ名前・同じ形の hand_camera がある
"""
import numpy as np

from PIL import Image

from robosim import api, cameras
from robosim.sim import RobotError

SETTLE_S = 1.5  # 撮る前に止まって待つ時間（実機と同じ。揺れが収まるのを待つ）
SHOOT_S = 2.5   # 撮るのにかかる時間（実機は、明るさがそろうまで 16 枚ほど読む。12/25 夜 arm2: 毎秒 15 枚にして 2.5 秒、呼んでから約 4 秒。毎秒 5 枚の時は 5.5 秒）


def _shoot_s():
    """手のカメラで撮るのにかかる時間。アームごとに測った値（arms.py の hand_shoot_s）。無ければ SHOOT_S。"""
    from robosim import arms
    return float(arms.get().get("hand_shoot_s", SHOOT_S))


# 実機の手のカメラ（RealSense D405）に近づける崩れ（12/24）
HAND = dict(
    MIN_RANGE=0.07,    # これより近い所は測れない（0 になる）
    EDGE_JUMP=0.004,   # となりの画素とこれ以上深さが違う所（物のふち）は、抜けるか、前後の間の値になる
    EDGE_DROP=0.6,     # ふちの画素が抜ける割合（残りは前後の間の値＝浮いた点）
    HOLE_FRAC=0.03,    # 包装の光る所などで、かたまって抜ける割合（12/24 の実機の写真の大きな穴は、半透明のトレイ・コンテナとケーブルだった）
    SHIFT_PX=1,        # 色と深さの画素の並びのずれ（最大、画素）
    CAL_MM=3.0,        # カメラの取り付けの位置のずれ（1回の実行の間は同じ。カメラの向きのどちらにも）
    CAL_DEG=0.6,       # カメラの取り付けの向きのずれ（1回の実行の間は同じ）
    FLAT_MM=0.0,       # 机の面に沿って、見える点がずれる量（1回の実行の間は同じ。上のカメラの校正のずれ）
    JIT_MM=0.8,        # 撮るたびのばらつき
    WAVE_MM=2.6,       # 深さが大きくうねる量（標準偏差）。実機の D405 は、何も無いトレイの上で 2.5〜4.3mm うねる（12/24 の写真）
    WAVE_PX=40,        # うねりの大きさ（画素）
)

# 実機のプログラム（realrun）が読む写真の大きさとカメラの中身の値（12/24、実機の RealSense が返した値）。
# 12/25 夕: 上のカメラは 1280×720 で読む（640×480 は左右を切り落とした 55°で、机の左右が写らなかった。1280×720 は 70°）。
# 手のカメラは 640×480 のまま。参加者が受け取る写真を実機と同じにする
REAL_INTRINSICS = {
    "overhead": dict(width=1280, height=720, fx=913.5627, fy=912.1407, cx=638.3574, cy=375.4287),
    "hand": dict(width=640, height=480, fx=392.4183654785156, fy=391.7736511230469,
                 cx=317.7246398925781, cy=232.82073974609375),
}
_load_cams = cameras.load


def _real_cams() -> dict:
    cams = _load_cams()
    for name, v in REAL_INTRINSICS.items():
        cams[name].update(v)
    from robosim import arms
    cams["overhead"].update(arms.get().get("overhead_K", {}))  # 12/25 夕: 台ごとの上のカメラの中身の値
    cams["hand"].update(arms.get().get("hand_K", {}))  # 12/25 夜: 台ごとの手のカメラの中身の値（arm1。arm2 は上の値のまま）
    return cams


cameras.load = _real_cams


def _wave(rng, h, w, px, mm):
    """なめらかにうねる深さの誤差（メートル）。粗い升目の乱数を、なめらかに広げて作る。"""
    gh, gw = h // px + 3, w // px + 3
    g = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
    big = np.asarray(Image.fromarray(g, mode="F").resize((gw * px, gh * px), Image.BICUBIC))
    oy, ox = rng.integers(0, px, 2)
    big = big[oy:oy + h, ox:ox + w]
    return big / max(float(big.std()), 1e-6) * mm / 1000


def _rot(axis, deg):
    a = np.deg2rad(deg)
    x, y, z = axis
    c, s_, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x*x*C, x*y*C - z*s_, x*z*C + y*s_], [y*x*C + z*s_, c + y*y*C, y*z*C - x*s_],
                     [z*x*C - y*s_, z*y*C + x*s_, c + z*z*C]])


def _realistic(depth, T, sh, P=HAND, key="_cal_err"):
    """シミュレータのきれいな深さと位置を、実機のカメラくらいに崩す。P は崩し方の大きさ、key はずれを覚えておく名前。"""
    rng = sh.rng
    d = depth.copy()
    # 大きなうねり（実機の深さは、平らな所でも数mm 波打つ）
    if P.get("WAVE_MM", 0) > 0:
        d = np.where(d > 0, d + _wave(rng, *d.shape, P["WAVE_PX"], P["WAVE_MM"]), 0.0)
    # 物のふち: 抜ける、または前後の間の値（浮いた点）になる。
    # 12/24: 1画素ずつの乱れをふちと間違えないよう、3×3 でならした深さでも段差がある所だけをふちにする
    #（実機の上のカメラで、ぽつんと1画素だけ抜けた所は 0.01%）
    e = np.zeros(d.shape, dtype=bool)
    e[:, 1:] |= np.abs(np.diff(d, axis=1)) > P["EDGE_JUMP"]
    e[1:, :] |= np.abs(np.diff(d, axis=0)) > P["EDGE_JUMP"]
    sm = d.copy()
    for ax in (0, 1):
        sm = (np.roll(sm, 1, axis=ax) + sm + np.roll(sm, -1, axis=ax)) / 3
    big = np.zeros(d.shape, dtype=bool)
    big[:, 1:-1] |= np.abs(sm[:, 2:] - sm[:, :-2]) > 0.5 * P["EDGE_JUMP"]
    big[1:-1, :] |= np.abs(sm[2:, :] - sm[:-2, :]) > 0.5 * P["EDGE_JUMP"]
    e &= big
    e[:, :-1] |= e[:, 1:]
    e &= d > 0
    r = rng.random(d.shape)
    blend = 0.5 * (np.roll(d, 1, axis=1) + d)
    d = np.where(e & (r < P["EDGE_DROP"]), 0.0, np.where(e, blend, d))
    # かたまって抜ける所。12/24: 実機の穴は丸みのある不規則な形で大きさもまちまちなので、
    # 大小2つのなめらかな乱数を足して、上から HOLE_FRAC の割合の所を抜く
    h, w = d.shape
    if P["HOLE_FRAC"] > 0:
        f = _wave(rng, h, w, 18, 1.0) + 0.7 * _wave(rng, h, w, 55, 1.0)
        d[f > np.quantile(f, 1.0 - P["HOLE_FRAC"])] = 0.0
    d[d < P["MIN_RANGE"]] = 0.0
    # 色と深さの画素のずれ
    dx, dy = rng.integers(-P["SHIFT_PX"], P["SHIFT_PX"] + 1, 2)
    dy, dx, H, W = int(dy), int(dx), *d.shape  # 回り込ませない
    d = np.pad(d, ((abs(dy), abs(dy)), (abs(dx), abs(dx))), mode="edge")[abs(dy) - dy:abs(dy) - dy + H, abs(dx) - dx:abs(dx) - dx + W]
    # 取り付けのずれ（実行ごとに固定）と、撮るたびのばらつき
    if not hasattr(sh, key):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        a = rng.uniform(0, 2 * np.pi)
        flat = np.array([np.cos(a), np.sin(a), 0.0]) * P["FLAT_MM"] / 1000
        setattr(sh, key, (rng.normal(size=3) / np.sqrt(3) * P["CAL_MM"] / 1000, _rot(ax, P["CAL_DEG"]), flat))
    t_err, R_err, flat = getattr(sh, key)
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R_err, t_err
    T = np.asarray(T, dtype=float) @ E
    T[:3, 3] += flat + rng.normal(0, P["JIT_MM"] / 1000, 3)
    return d, T


def hand_camera(self, why: str = "") -> dict:
    """手のカメラで 1 枚撮る。返すのは

    - color: 色の写真（高さ×幅×3、0〜255 の RGB）
    - depth: 深さ（高さ×幅、メートル。カメラからの奥行き。0 は測れなかった所）。color と同じ画素の並び
    - K: カメラの中身の値（3×3。fx・fy は焦点距離、cx・cy は写真の真ん中、どれも画素）
    - T_base_cam: カメラの位置と向き（4×4。カメラの座標 x 右・y 下・z 前 → アームの座標）

    画素 (u, v) の深さ d から、アームの座標の点は  T_base_cam @ [ (u-cx)*d/fx, (v-cy)*d/fy, d, 1 ]。
    """
    with self._act("手のカメラで撮る", why):
        s = self._sim
        self._wait(SETTLE_S)
        color, depth, T = s._shooter.shoot(s.data, "hand")
        depth, T = _realistic(depth, T, s._shooter)
        self._wait(_shoot_s())
        c = s.cams["hand"]
        K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])
        return dict(color=color, depth=depth, K=K, T_base_cam=T)


def _not_here(name: str):
    def f(self, *a, **k):
        raise RobotError(f"robot.{name} はこの課題では使えません。基本の動き（move_to・open_gripper・close_gripper・"
                         "rotate_gripper・gripper_width など）と、scene.overhead_camera()・robot.hand_camera() を組み合わせて作ってください")
    f.__name__ = name
    return f


api.Robot.hand_camera = hand_camera
for _n in ("pick", "place", "look_closer", "is_holding"):  # is_holding: 12/25 に外した。gripper_width で自分で決める
    setattr(api.Robot, _n, _not_here(_n))


# ---- 動き方を実機のプログラム（realrun、12/24）に合わせる ----
# 実機は move_to の speed を使わない（いつも同じ速さ）。シミュレータも、指定された速さを使わずにいつもの速さで動く
SPEED = 0.10
# 実機はグリッパをその場では回さず、次の move_to の途中で回す（その場で回すと 1 回 11 秒かかったため）。
# 動かずに open_gripper・close_gripper を呼ぶと、その前にその場で回す（12/25 の 0.3 rad/s で 1.5 秒）
TURN_HERE_S = 1.5  # 12/25 実機 arm2（関節 0.3 rad/s）: その場で回して開くまで 2 秒

_move_to = api.Robot._move_to
_open = api.Robot._open_gripper
_close = api.Robot._close_gripper


def _pending_turn(self):
    return getattr(self, "_turn", ("none",))


def rotate_gripper(self, angle_deg, why: str = "") -> None:
    """真上から見たグリッパの向きを決める（度、-90〜90）。None で無理のない向きに戻す。
    実機と同じく、その場では回らず、次に move_to で動くときに回る。"""
    if angle_deg is not None and not -90 <= float(angle_deg) <= 90:
        raise RobotError("グリッパの向きは -90 〜 90 度で指定してください")
    text = "グリッパの向きを戻す" if angle_deg is None else f"グリッパを {float(angle_deg):.0f} 度に向ける"
    with self._act(text + "（次に動くときに回る）", why):
        self._turn = ("set", None if angle_deg is None else float(angle_deg))


def _apply_turn(self, here: bool) -> None:
    t = _pending_turn(self)
    if t[0] != "set":
        return
    self._turn = ("none",)
    api.Robot._rotate_gripper(self, t[1])
    if here:
        self._wait(TURN_HERE_S)


def _move_to_real(self, position, speed: float = SPEED) -> None:
    _apply_turn(self, here=False)
    _move_to(self, position, SPEED)


def _open_real(self, *a, **k):
    _apply_turn(self, here=True)
    return _open(self, *a, **k)


def _close_real(self, *a, **k):
    _apply_turn(self, here=True)
    return _close(self, *a, **k)


api.Robot.rotate_gripper = rotate_gripper
api.Robot._move_to = _move_to_real
api.Robot._open_gripper = _open_real
api.Robot._close_gripper = _close_real


# ---- 箱の壁にぶつかる動きは、動かずに断る（実機の realrun にも同じ決まりがある。12/24）----
# 箱の上（壁の外側から BOX_MARGIN 以内）では、手先の高さを BOX_CLEAR_Z より下げない。
# 箱は机の真ん中にあるので、向こう側のお菓子へ低いまま動くと腕が壁に当たる。放すのは BOX_CLEAR_Z 以上から
BOX_CLEAR_Z = 0.11
BOX_MARGIN = 0.02
BOX_WALL_T = 0.008


def _box_rects(sim):
    from robosim import tasks as T
    out = []
    for name in (sim.task.boxes if sim.task else []):
        (cx, cy), (hx, hy) = T.BOXES[name]["pos"], T.box_half(name)
        ex, ey = T.BOXES[name].get("seen", (0.0, 0.0))  # 実機と同じく、測った箱の場所で判定する（real_desk）
        cx, cy = cx + ex, cy + ey
        out.append((name, cx, cy, hx + BOX_WALL_T + BOX_MARGIN, hy + BOX_WALL_T + BOX_MARGIN))
    return out


def _check_box_path(self, goal) -> None:
    s = self._sim
    start = np.asarray(s.tcp_position(), dtype=float)
    goal = np.asarray(goal, dtype=float)
    n = max(2, int(np.linalg.norm(goal - start) / 0.005) + 1)
    for name, cx, cy, hx, hy in _box_rects(s):
        for k in range(n + 1):
            p = start + (goal - start) * k / n
            if abs(p[0] - cx) < hx and abs(p[1] - cy) < hy and p[2] < BOX_CLEAR_Z - 1e-4:
                if k == 0 and np.linalg.norm(goal - start) < 1e-4:
                    break
                raise RobotError(
                    f"この動きは箱（{name}）の壁に当たるので、動かしませんでした。箱の上（壁の外側から {BOX_MARGIN * 100:.0f}cm 以内）"
                    f"では、手先を z={BOX_CLEAR_Z} より下げられません。いったん上げてから箱の上を通ってください")


_move_to_turn = api.Robot._move_to


def _move_to_safe(self, position, speed: float = SPEED) -> None:
    _check_box_path(self, api.Robot._check(position))
    _move_to_turn(self, position, speed)


api.Robot._move_to = _move_to_safe


# ---- 動ける範囲を、実機の realrun（RANGE）と同じにする（12/24）----
# シミュレータの本体は x 0.15〜0.50、y ±0.38 だったが、実機はその外を断る。同じプログラムが実機で止まらないように
from robosim import sim as _S  # noqa: E402

# 12/25 夕: 動ける範囲を、四角（前 15〜45cm・左右 ±30cm）から、土台を中心にした円にした（「普通はロボット
# アームを中心とする円」）。半径 12〜55cm、土台より前（x ≥ 0）。範囲の中でも腕が届かない所（遠くて高い所など）は、
# 実機と同じく、届くいちばん遠い所で止まって「注意」が出る。実機の届く半径（arm1、関節の範囲込み、どの向きでも）: 机の面 48cm、z 5cm 50cm、12cm 46cm、20cm 34cm
_S.WORKSPACE.clear()
_S.WORKSPACE.update(r=(0.12, 0.55), x_min=0.0, z=(0.008, 0.20))


# ---- 開始の位置を、実機と同じ「関節が全部 0 の、腕を折りたたんだ姿勢」にする（12/24）----
# 実機の home は関節で動く（手先は x 0.26 / z 0.18 あたり、グリッパは上向き）。上のカメラで撮るときもこの姿勢で、
# 腕が写真の真ん中の手前に写る。home から 12cm より低い所へ行くときは、まず (0.25, 0, 0.15) へ関節で動いてから続ける（realrun と同じ）。
HOME_Q = np.array([0.0, -0.045, 0.2, -0.4, 0.0, 0.0])  # 12/24: 上のカメラの写真で、実機の home の腕（黄緑の棒）と 9 画素以内で重なる角度


def _home_q():
    """選んだアームの home の姿勢（arms.py）。無ければ HOME_Q"""
    from robosim import arms
    return np.array(arms.get().get("home_q", HOME_Q), dtype=float)


HOME_S = 9.0           # 12/25 実機 arm2（関節 0.3 rad/s）: 机の上から home へ戻って上で撮るまで 12 秒
LEAVE_POS = np.array([0.25, 0.0, 0.15])
LEAVE_S = 5.0          # home から LEAVE_POS まで（12/25 実機 0.3 rad/s: home から机の上まで 8 秒）


def _joint_move(s, q_goal, seconds):
    import mujoco
    from robosim.sim import CONTROL_EVERY
    m, d = s.model, s.data
    q0 = np.array(s._q_cmd, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    n = max(1, int(round(seconds / m.opt.timestep)))
    for i in range(n):
        if i % CONTROL_EVERY == 0:
            a = min(1.0, (i + CONTROL_EVERY) / n)
            a = a * a * (3 - 2 * a)
            s._q_cmd = q0 + a * (q_goal - q0)
            d.ctrl[s._arm_u] = s._q_cmd
        mujoco.mj_step(m, d)
        if i % 8 == 0:
            s._tick()
    s._q_cmd = q_goal.copy()
    d.ctrl[s._arm_u] = s._q_cmd
    s._pos_cmd = np.array(s.tcp_position(), dtype=float)


def _go_home(self) -> None:
    s = self._sim
    if getattr(s, "_at_home", False):
        return
    s._yaw = None
    self._turn = ("none",)
    _joint_move(s, _home_q(), HOME_S)
    s._at_home = True


def _leave_home(self, goal) -> None:
    """home から出る。行き先が 12cm より低いときは、まず LEAVE_POS（箱の手前の高い所）へ関節で動く。
    高いときは、行き先へそのまま関節で動く（realrun と同じ）。"""
    s = self._sim
    if not getattr(s, "_at_home", False):
        return
    p = LEAVE_POS if goal[2] < 0.12 else np.asarray(goal, dtype=float)
    q, err = s._ik_any(p, s._tool_quat(p, None))
    _joint_move(s, q, LEAVE_S)
    s._pos_cmd = p.copy()
    s._at_home = False


_move_to_box = api.Robot._move_to


def _move_to_from_home(self, position, speed: float = SPEED) -> None:
    goal = api.Robot._check(position)  # 範囲の外なら、home から出る前に断る
    _leave_home(self, goal)
    _move_to_box(self, position, speed)


def _home_real(self) -> None:
    _go_home(self)


api.Robot._move_to = _move_to_from_home
api.Robot._home = _home_real
api.Robot._clear_view = _home_real

# 回すのが待っていても、home にいる間は回さない（次に動くときに回る。実機の realrun と同じ）
_apply_turn_orig = _apply_turn


def _apply_turn(self, here: bool):  # noqa: F811
    if getattr(self._sim, "_at_home", False):
        return
    _apply_turn_orig(self, here)


_S_reset = _S.Sim._reset


def _reset_at_home(self, task: str, seed: int):
    out = _S_reset(self, task, seed)
    import mujoco
    m, d = self.model, self.data
    hq = _home_q()
    d.qpos[self._arm_q] = hq
    d.ctrl[self._arm_u] = hq
    self._q_cmd = hq.copy()
    from robosim import arms
    half = min(_S.FINGER_MAX, arms.get().get("grip_max", 2 * _S.FINGER_MAX) / 2)  # 指は、選んだアームで開けるいちばん広い幅（アーム2 は 55mm）
    d.qpos[self._fin_q] = half
    d.ctrl[self._fin_u] = half
    mujoco.mj_forward(m, d)
    self._pos_cmd = np.array(self.tcp_position(), dtype=float)
    self._at_home = True
    return out


_S.Sim._reset = _reset_at_home


# ---- 実機の深さに近づける（12/24 夜、実機の写真と重ねて合わせた）----
# 実機は、同じ所から撮れば毎回ほぼ同じ深さになる（2 枚の差の幅: 上 1.5mm、手 2.0mm）。うねり・穴・ずれは
# 撮るたびには変わらず、置いてある物と撮る位置で決まる。RealSense は左右 2 つの目のずれを小さな窓で探すので、
# ・細い物・小さい物はぼやける（箱の壁 8cm が、高さ 7cm・幅 2.5cm の山に見える）
# ・2 つの目の片方にしか写らない所は測れない（手のカメラでは、写真の左のふちに 22〜37 画素の帯）
# ・黒い物（腕・グリッパの指・台座）と、半透明の箱の壁は測れない（ところどころ）
REAL = {
    "hand": dict(MIN_RANGE=0.07, BLUR=9, BASE=0.018, DISP_MAX=12, BAND=True, CLEAR_P=0.0, LIP_P=1.0, CLEAR_SEE=0.4, CLEAR_PX=20, DARK_P=0.25, HOLE_FRAC=0.002,
                 WAVE_MM=1.3, WAVE_PX=40, NOISE_MM=0.12, SHIFT_PX=1, CAL_MM=3.0, CAL_DEG=0.6, FLAT_MM=0.0,
                 POSE_MM=2.0),   # POSE_MM: 腕の姿勢ごとの、手のカメラの位置の計算のずれ（同じ姿勢なら同じ）
    # 画素で決めた値（BLUR・DISP_MAX・CLEAR_PX・WAVE_PX・SHIFT_PX）は 640×480 で合わせた値の 1.5 倍（1280×720 は 1 画素が 2/3）
    "overhead": dict(MIN_RANGE=0.28, BLUR=23, BASE=0.05, DISP_MAX=68, BAND=False, CLEAR_P=0.008, LIP_P=0.12, CLEAR_SEE=0.95, CLEAR_PX=12, DARK_P=0.2, HOLE_FRAC=0.001,
                     WAVE_MM=1.6, WAVE_PX=90, NOISE_MM=0.33, SHIFT_PX=3, CAL_MM=1.0, CAL_DEG=0.3, FLAT_MM=15.0,
                     POSE_MM=0.3, SHOT_MM=1.0, FLICKER=0.3),
}
import os as _os  # noqa: E402
for _k in list(REAL["overhead"]):  # 合わせる試し用: RL_OVER_<名前> で上のカメラの値を変える（例: RL_OVER_BLUR=9）
    if _os.environ.get("RL_OVER_" + _k):
        REAL["overhead"][_k] = type(REAL["overhead"][_k])(float(_os.environ["RL_OVER_" + _k]))
# CLEAR_SEE: 半透明の壁を「測れる」割合（残りは通りぬけて机を測る）。12/25 夜: 上のカメラは 0.55 → 0.95。実機の 1280×720 では
#   箱の縁の高さ（7〜10cm）の点が約 7,500（0.55 では約 3,000 で、壁の所の高さは真ん中 1.2cm。縁から箱が見つからなかった）
# SHOT_MM: 撮るたびに揺れる量（上のカメラは、同じ所から 2 回撮って 1.5mm くらい違う）
# FLICKER: 穴のふちの画素が、撮るたびに抜けたり戻ったりする割合（上のカメラは、穴の 4 分の 1 が入れかわる）


def _classes(s):
    """geom ごとに、黒い物か・半透明の物か（1 回の実行の間は同じ）。"""
    sh = s._shooter
    if getattr(sh, "_cls_model", None) is not s.model:
        m = s.model
        rgba = np.array([m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g] for g in range(m.ngeom)])
        lum = 0.3 * rgba[:, 0] + 0.59 * rgba[:, 1] + 0.11 * rgba[:, 2]
        sh._cls = (lum < 0.15, rgba[:, 3] < 0.99)
        sh._cls_model = m
    return sh._cls


def _lips(s):
    """geom ごとに、箱の上のふちか（real_look が boxlip_… と名前を付ける）。"""
    sh = s._shooter
    if getattr(sh, "_lip_model", None) is not s.model:
        m = s.model
        sh._lip = np.array([(m.geom(g).name or "").startswith("boxlip_") for g in range(m.ngeom)], dtype=bool)
        sh._lip_model = m
    return sh._lip


def _segment(s, name):
    sh = s._shooter
    r = sh.renderer
    r.enable_segmentation_rendering()
    r.update_scene(s.data, camera=name, scene_option=sh.option)
    seg = r.render()[..., 0].copy()
    r.disable_segmentation_rendering()
    return seg


def _shift(a, k, ax, fill):
    """a を ax の向きに k ずらす。はみ出した所は fill（np.roll と違って、反対の端へ回り込まない）。"""
    out = np.roll(a, k, ax)
    idx = [slice(None)] * a.ndim
    idx[ax] = slice(0, k) if k > 0 else slice(k, None)
    out[tuple(idx)] = fill
    return out


def _box_blur(d, w):
    if w <= 1:
        return d
    ok = (d > 0).astype(float)
    p = ((w // 2 + 1, w // 2), (w // 2 + 1, w // 2))

    def sm(a):
        c = np.cumsum(np.cumsum(np.pad(a, p), 0), 1)
        return c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]
    s_, n = sm(d * ok), sm(ok)
    return np.where((n > 0.3 * w * w) & (d > 0), s_ / np.maximum(n, 1), 0.0)


def _occlusion(d, fx, base):
    """2 つ目の目から見えない所（右の目が左の目の写真の右側にある、と考える）と、写真の左のふちの帯。"""
    H, W = d.shape
    u = np.arange(W, dtype=float)[None, :]
    ur = u - np.where(d > 0, fx * base / np.maximum(d, 1e-6), 0.0)
    rmin = np.minimum.accumulate(ur[:, ::-1], axis=1)[:, ::-1]
    nxt = np.concatenate([rmin[:, 1:], np.full((H, 1), np.inf)], 1)
    return ur >= nxt, ur < 0  # 12/25: 「- 0.5」の余裕があると、1 画素に満たないずれ（上のカメラのお菓子のふち）でも 1 画素の穴になった


def _pose_rng(sh, name, T, salt):
    """同じ実行・同じ撮る位置なら、同じ乱数（撮る位置は 5mm・約 1 度で丸める）。"""
    import zlib
    t = np.round(np.asarray(T)[:3, 3] / 0.005).astype(np.int64)
    r = np.round(np.asarray(T)[:3, :3].ravel() / 0.02).astype(np.int64)
    key = zlib.crc32(name.encode() + t.tobytes() + r.tobytes())
    return np.random.default_rng([sh._run_seed, salt, key])


def shoot_real(s, name):
    """実機の RealSense のような深さで 1 枚撮る。返すのは color, depth, T（T は校正のずれ込みの、カメラの位置と向き）。"""
    import zlib
    P = REAL[name]
    sh = s._shooter
    color, depth, T_true = sh.shoot(s.data, name, noise=False)
    seg = _segment(s, name)
    dark, clear = _classes(s)
    c = s.cams[name]
    if getattr(sh, "_run_seed", None) is None:
        sh._run_seed = int(sh.rng.integers(0, 2**31))
    run = getattr(sh, "_run_state", None)
    if run is None:
        run = sh._run_state = {}
    if name not in run:  # 1 回の実行の間は同じ: うねり・取り付けのずれ・色と深さのずれ
        rr = np.random.default_rng([sh._run_seed, zlib.crc32(name.encode())])
        ax = rr.normal(size=3)
        ax /= np.linalg.norm(ax)
        a = rr.uniform(0, 2 * np.pi)
        run[name] = dict(
            wave=_wave(rr, *depth.shape, P["WAVE_PX"], P["WAVE_MM"]),
            t_err=rr.normal(size=3) / np.sqrt(3) * P["CAL_MM"] / 1000,
            R_err=_rot(ax, P["CAL_DEG"]),
            flat=np.array([np.cos(a), np.sin(a), 0.0]) * P["FLAT_MM"] / 1000,
            shift=tuple(int(v) for v in rr.integers(-P["SHIFT_PX"], P["SHIFT_PX"] + 1, 2)))
    st = run[name]
    pr = _pose_rng(sh, name, T_true, 1)
    d = depth.copy()
    g = np.maximum(seg, 0)
    # 透明な箱: 深さのカメラの光は透明な壁を通りぬけて、後ろの物（机）を測ることが多い（実機の 12/24 の上の写真:
    # 高さ 8cm の壁が、多くの所で 1〜3cm にしか見えない）。壁が測れるのは、かたまった一部だけ
    see = P.get("CLEAR_SEE", 1.0)
    on_clear = (seg >= 0) & clear[g]  # 透明な物の画素（通りぬけた所も含む）
    if clear.any() and see < 1.0:
        mk = (seg >= 0) & clear[g]
        if mk.any():
            m = s.model
            old, og = m.geom_group.copy(), sh.option.geomgroup[5]
            m.geom_group[clear] = 5
            sh.option.geomgroup[5] = 0
            try:
                _c, behind, _t = sh.shoot(s.data, name, noise=False)
            finally:
                m.geom_group[:] = old
                sh.option.geomgroup[5] = og
            f = _wave(pr, *d.shape, P.get("CLEAR_PX", 4), 1.0) + 0.6 * _wave(pr, *d.shape, 3 * P.get("CLEAR_PX", 4), 1.0)
            thru = mk & (f <= np.quantile(f[mk], 1.0 - see))
            d[thru] = behind[thru]
            seg = seg.copy()
            seg[thru] = -1  # 通りぬけた所は、透明な物の穴の扱いをしない
    # 12/25: 箱の上のふち（張り出した所）は、実機ではどちらのカメラでもほぼ必ず抜けて、縁に沿った帯の穴になる
    lip = _lips(s)
    if lip.any() and P.get("LIP_P", 1.0) > 0:
        lm = (seg >= 0) & lip[np.maximum(seg, 0)]
        if lm.any():
            if P.get("LIP_P", 1.0) >= 1.0:
                d[lm] = 0.0
            else:  # ところどころ抜ける（上のカメラ）
                f = _wave(pr, *d.shape, 10, 1.0)
                d[lm & (f > np.quantile(f[lm], 1.0 - P["LIP_P"]))] = 0.0
    # 黒い物・半透明の物は、かたまって抜ける（同じ位置から撮れば同じ所）
    for cls, frac in ((dark, P["DARK_P"]), (clear, P["CLEAR_P"])):
        mk = (seg >= 0) & cls[g]
        if mk.any() and frac > 0:
            f = _wave(pr, *d.shape, 14, 1.0) + 0.6 * _wave(pr, *d.shape, 40, 1.0)
            d[mk & (f > np.quantile(f[mk], 1.0 - frac))] = 0.0
    occ, band = _occlusion(d, c["fx"], P["BASE"])
    # 12/25: 透明な壁の、通りぬけた所（奥の机）と測れた所の段差でも、穴の線にしない（実機の箱の中は、縁の帯のほかはほぼ測れている）
    d[occ & ~on_clear] = 0.0
    if P["BAND"]:
        d[band] = 0.0
    # 窓の中で、近い所と遠い所の 2 つの目のずれの差が大きい所は、平均にならずに測れない（実機は浮いた点ではなく穴になる）
    if P.get("DISP_MAX", 0) > 0:
        w = P["BLUR"]
        near = np.where(d > 0, d, np.inf)
        far = np.where(d > 0, d, 0.0)
        for ax in (0, 1):
            nm, fm = near.copy(), far.copy()
            for k in range(1, w // 2 + 1):  # 12/25: 端は折り返さない（np.roll だと下の指が上の端の「となり」になり、上の行が抜けた）
                nm = np.minimum(nm, np.minimum(_shift(near, k, ax, np.inf), _shift(near, -k, ax, np.inf)))
                fm = np.maximum(fm, np.maximum(_shift(far, k, ax, 0.0), _shift(far, -k, ax, 0.0)))
            near, far = nm, fm
        spread = c["fx"] * P["BASE"] * (1.0 / np.maximum(near, 1e-3) - 1.0 / np.maximum(far, 1e-3))
        d = _box_blur(d, P["BLUR"])
        # 12/25: 透明な壁の、通りぬける所と通りぬけない所の境目は、実機では穴にならない（波打った穴の線が出ていた）
        d[(spread > P["DISP_MAX"]) & np.isfinite(near) & ~on_clear] = 0.0
    else:
        d = _box_blur(d, P["BLUR"])
    if P["HOLE_FRAC"] > 0:
        f = _wave(pr, *d.shape, 18, 1.0) + 0.7 * _wave(pr, *d.shape, 55, 1.0)
        d[f > np.quantile(f, 1.0 - P["HOLE_FRAC"])] = 0.0
    if P.get("FLICKER", 0) > 0:  # 穴のふちが、撮るたびに少し変わる
        h0 = d <= 0
        edge = (_shift(h0, 1, 0, False) | _shift(h0, -1, 0, False) | _shift(h0, 1, 1, False) | _shift(h0, -1, 1, False)) & ~h0
        d[edge & (sh.rng.random(d.shape) < P["FLICKER"])] = 0.0
    shot = sh.rng.normal(0.0, P.get("SHOT_MM", 0) / 1000) if P.get("SHOT_MM", 0) else 0.0
    shot_wave = _wave(sh.rng, *d.shape, 30, P["SHOT_MM"]) if P.get("SHOT_MM", 0) else 0.0
    d = np.where(d > 0, d + st["wave"] + shot + shot_wave + sh.rng.normal(0.0, P["NOISE_MM"] / 1000, d.shape), 0.0)
    q = c.get("depth_scale_m", 0.001)
    d = np.where(d > 0, np.round(d / q) * q, 0.0)
    d[d < P["MIN_RANGE"]] = 0.0
    # 12/25: 回り込ませない（np.roll だと、左のふちの抜けた帯が右のふちの 1 列に回り込み、右の端がいつも抜けていた）
    dy, dx = st["shift"]
    H, W = d.shape
    d = np.pad(d, ((abs(dy), abs(dy)), (abs(dx), abs(dx))), mode="edge")[abs(dy) - dy:abs(dy) - dy + H, abs(dx) - dx:abs(dx) - dx + W]
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = st["R_err"], st["t_err"]
    T = np.asarray(T_true, dtype=float) @ E
    T[:3, 3] += st["flat"] + pr.normal(0, P["POSE_MM"] / 1000, 3)
    return color, d, T


def hand_camera(self, why: str = "") -> dict:  # noqa: F811
    """手のカメラで 1 枚撮る。返すのは

    - color: 色の写真（高さ×幅×3、0〜255 の RGB）
    - depth: 深さ（高さ×幅、メートル。カメラからの奥行き。0 は測れなかった所）。color と同じ画素の並び
    - K: カメラの中身の値（3×3。fx・fy は焦点距離、cx・cy は写真の真ん中、どれも画素）
    - T_base_cam: カメラの位置と向き（4×4。カメラの座標 x 右・y 下・z 前 → アームの座標）

    画素 (u, v) の深さ d から、アームの座標の点は  T_base_cam @ [ (u-cx)*d/fx, (v-cy)*d/fy, d, 1 ]。
    """
    with self._act("手のカメラで撮る", why):
        s = self._sim
        self._wait(SETTLE_S)
        color, depth, T = shoot_real(s, "hand")
        self._wait(_shoot_s())
        c = s.cams["hand"]
        K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])
        return dict(color=color, depth=depth, K=K, T_base_cam=T)


api.Robot.hand_camera = hand_camera


# ---- 向きを指定しないとき（rotate_gripper(None)）の向きを、実機の realrun と同じ 90 度にする（12/25）----
# realrun は yaw が None のとき、いつも 90 度で動く（L.tool_rotation に同じ式）。シミュレータは腕の付け根から見た
# 方向に合わせていたので、手のカメラの向きが 60〜90 度違い、見える所がまるで違った。
_tool_quat_orig = _S.Sim._tool_quat


def _tool_quat_real(pos, yaw=None, pitch=None):
    return _tool_quat_orig(pos, np.pi / 2 if yaw is None else yaw, pitch)


_S.Sim._tool_quat = staticmethod(_tool_quat_real)
