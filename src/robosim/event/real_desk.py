"""試作: 実機の机（arm2、12/24）に合わせた課題 collect_real。staff repo の src に入れる前の、実行時の足し算。

実機と同じにしたこと
- 箱: 箱（blue_box。実物は半透明のミニコンテナ）・緑の箱の場所・大きさ・壁の高さを、実機の上のカメラで測った値に（実機 realrun.py の BOXES と同じ）
- scene.boxes() の position は「ここで放せば入る点」（実機と同じ値）。箱の真ん中は inner_center に入れる
- 置き方（12/24 に変更）: トレイは使わない。箱を机の真ん中（腕の正面）に置き、お菓子は箱のまわりの机の上に、
  箱から 5cm 以上離してばらまく
- 毎回ばらつく所: お菓子の場所と向き、箱の場所（十字のテープの真上 ±5mm）（シードで変わる）
- 上のカメラのずれ（hard_sim_patch と同じ: 1.5cm の決まった向き＋物ごと 0.6cm、向き 8 度）
- 速さ（12/25 に関節 0.3 rad/s へ上げ、区切らずに 1 回で動かすようにした arm2 で測り直した）: 1 回の move_to は
  止まって直すまでの 3 秒＋手先 0.13 m/s（10cm で 4 秒、35cm で 5 秒、40cm で 6 秒）
- 近くで見直す: 実機は手のカメラの起動に 15 秒ほどかかる → 14 秒を足す
決まり: 取れた数だけもらえる（どの種類も箱 blue_box へ）。5 分。
"""
import os
import sys

import mujoco
import numpy as np

from . import hard  # noqa: E402,F401  (寄せた置き方、上のカメラのずれ)

from robosim import api as A  # noqa: E402
from robosim import arms  # noqa: E402
from robosim import sim as S  # noqa: E402
from robosim import tasks as T  # noqa: E402

REAL_BOXES = {  # 中心 x, y、内側の半分 x, y、壁の高さ、放す点 x, y（実機 12/22 測定、Y_FIX 込み）
    # 箱: ダイソー「ミニコンテナ（ナチュラル）」JAN 4993593015420。内寸 11.6×14.6cm、高さ 8.0cm（12/25 夜に定規で測った。商品の表示は 8.7cm）。
    # 12/24 夜の実機の手のカメラでは、縁の上が机から約 80mm に写った（箱ではなく、カメラの測り方のずれ。調べ中）
    # 12/25 夜: 実機の机で決めた場所（arm1 の写真で中心 (0.402, -0.018)）。腕の正面、長い辺が前後（x）。それまでは (0.33, 0)・長い辺が左右
    "blue_box": ((0.40, 0.0), (0.073, 0.058), 0.080, (0.39, 0.0)),
    # 上の縁の外側は 142×170mm（12/24 夜の実機の手のカメラ2か所と上の色の写真で測った）。内寸 11.6×14.6 に壁 8mm・つば 6mm で 144×174mm
    "green_box": ((0.37, -0.321), (0.058, 0.073), 0.080, (0.33, -0.29)),
    # 早く終わったチームの次の課題 collect_sort。同じミニコンテナを 2 つ、机の十字のテープを中心に左右に並べる
    # （12/26: 1 箱のときと同じ、長い辺が前後の向き。外形の幅 14.4cm、真ん中どうし 15cm で、間は約 6mm）。左にチョコ、右にチョコ以外
    "choco_box": ((0.40, 0.075), (0.073, 0.058), 0.080, (0.39, 0.075)),
    "other_box": ((0.40, -0.075), (0.073, 0.058), 0.080, (0.39, -0.075)),
}
T.BOXES["choco_box"] = dict(T.BOXES["blue_box"], label="左の箱（チョコ）")
T.BOXES["other_box"] = dict(T.BOXES["blue_box"], label="右の箱（チョコ以外）")
PAIR = ("choco_box", "other_box")  # 2 つの箱は、並べたまま一緒にずれる（係の人が 2 つ並べて置く）
TRAY = None  # 12/24: トレイは使わない
DROP = {n: v[3] for n, v in REAL_BOXES.items()}  # 今の回の放す点（build でずらす）

for n, (c, h, w, _d) in REAL_BOXES.items():
    T.BOXES[n] = dict(T.BOXES[n], pos=c, half=h, wall=w)

# 当日は係の人が手で並べ直すので、毎回ばらつく所もシードで変える
SHIFT_ON_PLUS = 0.005  # 箱は机の緑の十字の真上（2 つなら十字を中心に左右）に置く。係の人が手で置くばらつき ±5mm
# 実機は、その回の箱の場所を上のカメラで測る（realrun）。測った場所は本当の場所から 1cm くらいずれる。
# scene.boxes() と、箱の壁に当たる動きを断る判定は、この「測った場所」を使う（実機と同じ）
SEEN_ERR = 0.01
T.LEVELS[99] = dict(T.LEVELS[3])


def _plus():
    """選んでいるアームの机の、十字のテープの真ん中。"""
    t = (arms.get().get("tape") or {}).get("plus")
    return tuple(t["center"]) if t else REAL_BOXES["blue_box"][0]


def _jitter(rng):
    """箱の場所を決める。十字のテープの真上 ±5mm。並べた 2 つの箱（PAIR）は一緒にずれる（ぶつからない）。"""
    px, py = _plus()
    ox, oy = px - REAL_BOXES["blue_box"][0][0], py - REAL_BOXES["blue_box"][0][1]
    pair = rng.uniform(-SHIFT_ON_PLUS, SHIFT_ON_PLUS, 2)
    for n, (c, _h, _w, d) in REAL_BOXES.items():
        bx, by = pair if n in PAIR else rng.uniform(-SHIFT_ON_PLUS, SHIFT_ON_PLUS, 2)
        T.BOXES[n]["pos"] = (c[0] + ox + bx, c[1] + oy + by)
        DROP[n] = (d[0] + ox + bx, d[1] + oy + by)
        T.BOXES[n]["seen"] = tuple(float(v) for v in rng.uniform(-SEEN_ERR, SEEN_ERR, 2))


# お菓子を置く所: 机の上の、腕の届く所（動ける範囲より少し内側）。箱から GAP 以上、腕の台座のそばは避ける
AREA = ((0.05, 0.47), (-0.47, 0.47))  # 12/26: 外側まで広く置く。お菓子の端がここ（テープの枠の内側）に収まる
# お菓子の真ん中は、土台から REACH_R の円の中（アームが届く所）。48cm は、シミュレータの両アームで、机の近く（z 1〜5cm）なら
# グリッパがどの向きでも届く（z 10cm では arm1 の 14% の向き、z 14cm では半分ほどが届かないので、遠い物には低めに近づく）
REACH_R = 0.48
GAP = 0.05          # 箱の壁の外側から、お菓子のいちばん近い所まで
# 箱が 2 つ（collect_sort）のときは、机の空きが減るので少し詰める（30 回のうち 30 回置ける。0.05/0.45 では 0 回）
GAP_TWO, REACH_R_TWO = 0.03, 0.48
APART = 0.025       # お菓子どうしの間（12/26: 1cm ではとなりの物に指が当たりやすかった）
WALL_T = 0.008      # 箱の壁の厚み
ARM_ZONE = (0.25, 0.12)  # x がこれより小さく、|y| がこれより小さい所は、腕の台座のそば（上のカメラでも数えない）


def _foot(kind):
    k = T.KINDS[kind]
    if k.get("shape") == "cylinder":
        return k["size"][0], k["size"][0]
    return max(k["size"][:2]), min(k["size"][:2])


def _rect_hit(a, b, margin):
    """向きのある長方形 2 つ（中心・向き・半分の長さ 2 つ）が、margin より近いか（分離軸で調べる）。"""
    (pa, ya, ra, wa), (pb, yb, rb, wb) = a, b
    d = np.asarray(pb) - np.asarray(pa)
    axes = [np.array([np.cos(t), np.sin(t)]) for t in (ya, ya + np.pi / 2, yb, yb + np.pi / 2)]
    for ax in axes:
        ext = lambda y, r, w: r * abs(np.cos(y) * ax[0] + np.sin(y) * ax[1]) + w * abs(-np.sin(y) * ax[0] + np.cos(y) * ax[1])
        if abs(d @ ax) > ext(ya, ra, wa) + ext(yb, rb, wb) + margin:
            return False
    return True


def _scatter_around_box(rng, kinds, boxes=("blue_box",), keep=()):
    """箱のまわりに、重ならないように 1 つずつ置く（お菓子どうしは APART 以上あける。向きを決めた長方形で調べる）。"""
    rects = [(T.BOXES[b]["pos"], T.box_half(b)) for b in boxes] + list(keep)  # keep: 箱のほかに空けておく所（中心、半分の大きさ）
    gap, reach = (GAP, REACH_R) if len(boxes) < 2 else (GAP_TWO, REACH_R_TWO)
    # 12/25 夕: 大きい物から置く（15 個だと、小さい物を先に散らすと大きい袋の入る所が無くなる）。返す順は kinds のまま
    order = sorted(range(len(kinds)), key=lambda i: -np.prod(_foot(kinds[i])))
    for _ in range(200):
        placed = []
        for kind in (kinds[i] for i in order):
            r, w = _foot(kind)
            for _try in range(400):
                x, y = rng.uniform(*AREA[0]), rng.uniform(*AREA[1])
                yaw = float(rng.uniform(-np.pi, np.pi))
                c, sn = abs(np.cos(yaw)), abs(np.sin(yaw))
                ex, ey = r * c + w * sn, r * sn + w * c  # 向きを決めた後の、x・y の向きの半分の長さ
                if any(abs(x - bx) < hx + WALL_T + gap + ex and abs(y - by) < hy + WALL_T + gap + ey
                       for (bx, by), (hx, hy) in rects):
                    continue
                if x < ARM_ZONE[0] + ex and abs(y) < ARM_ZONE[1] + ey:
                    continue
                if np.hypot(x, y) > reach or x - ex < 0.035 or x + ex > AREA[0][1] or abs(y) + ey > AREA[1][1]:
                    continue
                if any(_rect_hit(((x, y), yaw, r, w), q, APART) for q in placed):
                    continue
                placed.append(((x, y), yaw, r, w))
                break
            else:
                break
        if len(placed) == len(kinds):
            back = [None] * len(kinds)
            for i, q in zip(order, placed):
                back[i] = q
            return [(np.array(p), yaw) for p, yaw, _r, _w in back]
    raise RuntimeError("お菓子を置く場所が足りません")


def _pick(rng, items, n):
    """回ごとに置くお菓子を n 個選ぶ（並びの順は変えない）。大きい 4 種類からは 2〜3 つだけ（全部だと机に置けない配置が出る）。
    ほかの種類は、同じ物が 2 個まで出る（実機の机にも、同じお菓子が 2 個あることがある）。"""
    items = list(items)
    if not n:
        return items
    order = sorted(range(len(items)), key=lambda i: -np.prod(_foot(items[i])))
    big, small = order[:4], order[4:]
    nb = 3 if n >= 18 else 2
    return [items[i] for i in sorted([*rng.choice(big, nb, replace=False), *rng.choice(small * 2, n - nb, replace=False)])]


class RealTask(T.Task):
    def build(self, spec, rng):  # 見た目（real_look）はこれを包む。置き方を変える課題は _place を変える
        return self._place(spec, rng)

    def _place(self, spec, rng):
        _jitter(rng)
        for box in self.boxes:
            T._add_box(spec, box)
        n = self.extra.get("pick")
        if n:  # (いちばん少ない数, 多い数) から、回ごとに決める
            n = int(rng.integers(n[0], n[1] + 1))
        while True:
            items = _pick(rng, self.items, n)
            try:
                spots = _scatter_around_box(rng, items, self.boxes)
                break
            except RuntimeError:  # まれに置けない配置が出る: 1 つ減らして選び直す
                if not n or n <= 8:
                    raise
                n -= 1
        names, counts = [], {}
        for kind, (xy, yaw) in zip(items, spots):
            counts[kind] = counts.get(kind, 0) + 1
            name = f"{kind}_{counts[kind]}"
            T._add_item(spec, name, kind, xy, yaw, counts[kind] - 1, base_z=0.0)
            names.append(name)
        return names


class TowerTask(RealTask):
    """箱を使わず、十字のテープの上を空けて、いろいろなお菓子を置く（積みやすい物は必ず入れる）。結果は、いちばん高い塔の段数と高さ。"""

    def _place(self, spec, rng):
        _jitter(rng)
        # 積めるお菓子（stack）は必ず置き、残りはほかの種類から選ぶ（同じ種類は 2 個まで、大きい袋は 3 個まで）
        base = list(self.extra["stack"])
        n = int(rng.integers(self.extra["pick"][0], self.extra["pick"][1] + 1)) - len(base)
        rest = sorted((k for k in self.items if k not in base), key=lambda k: -np.prod(_foot(k)))
        big, small = rest[:4], rest[4:]
        while True:
            items = base + [str(k) for k in (*rng.choice(big, 3, replace=False), *rng.choice(small * 2, n - 3, replace=False))]
            try:
                spots = _scatter_around_box(rng, items, (), keep=[(_plus(), (0.05, 0.05))])
                break
            except RuntimeError:  # まれに置けない配置が出る: 1 つ減らして選び直す
                if n <= 5:
                    raise
                n -= 1
        names, counts = [], {}
        for kind, (xy, yaw) in zip(items, spots):
            counts[kind] = counts.get(kind, 0) + 1
            names.append(f"{kind}_{counts[kind]}")
            T._add_item(spec, names[-1], kind, xy, yaw, counts[kind] - 1, base_z=0.0)
        return names

    def measure(self, sim):
        """机から、お菓子どうしの接触をたどって段を数える。グリッパが触れている物は数えない。

        段: 机に載っている物が 1 段目、その上に載っている物が 2 段目、…。高さ: 塔のいちばん上の物の、上の面の高さ。
        """
        m, d = sim.model, sim.data
        body = {m.body(n).id: n for n in self._names(sim)}
        on_desk, touch, held = set(), {n: set() for n in body.values()}, set()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > 0.001:
                continue
            a, b = (body.get(int(m.geom_bodyid[g])) for g in (c.geom1, c.geom2))
            if a and b and a != b:
                touch[a].add(b)
                touch[b].add(a)
            elif a or b:
                other = int(m.geom_bodyid[c.geom2 if a else c.geom1])
                (on_desk if other == 0 else held).add(a or b)
        z = {n: float(d.body(n).xpos[2]) for n in touch}
        level = {}
        for n in sorted(touch, key=z.get):  # 低い物から順に、支えている物の段 + 1
            if n in held:
                continue
            if n in on_desk:
                level[n] = 1
                continue
            under = [level[k] for k in touch[n] if k in level and z[k] < z[n] - 0.004]
            if under:
                level[n] = max(under) + 1
        tall = max(level.values(), default=0)
        top = 0.0
        if tall >= 2:
            for n, lv in level.items():
                if lv >= 2:
                    h = T.KINDS[n.rsplit("_", 1)[0]]["size"]
                    top = max(top, z[n] + sum(abs(d.body(n).xmat[6 + i]) * h[i] for i in range(3)))
        text = f"{tall} 段、高さ {top * 100:.1f} cm" if tall >= 2 else "まだ積めていない"
        return dict(correct=tall if tall >= 2 else 0, total=len(level), success=False, wrong_box=[], not_in_box=[],
                    levels=tall if tall >= 2 else 0, height_cm=round(top * 100, 1), text=text)

    @staticmethod
    def _names(sim):
        return sim.items


items = ["hichew"] * 3 + ["chocoball"] * 3 + ["tirol"] * 3
T.BOXES["blue_box"]["label"] = "箱（ミニコンテナ）"  # 12/25: 名前は前の課題の blue_box のまま。実物は青ではない（半透明）
# 実機の机の課題（同じ机。collect_sort と tower は早く終わったチームの次の課題）
REAL_TASKS = ("collect_real", "collect_sort", "tower")
T.TASKS["collect_real"] = RealTask(
    "collect_real",
    "実機の机と同じ置き方。5分のあいだに、机の上のお菓子をできるだけたくさん箱（blue_box。色は青ではなく、半透明の"
    "ミニコンテナ）へ入れる。どの種類でもよい。箱は机の真ん中にあり、お菓子はそのまわりに置いてある。上のカメラは実物と同じくらい正確でない。",
    items, {k: "blue_box" for k in items},
    extra=dict(timed=True, time_limit=300.0, boxes=["blue_box"]),  # 実機の机のコンテナは1つ（12/24）
)
T.TASKS["collect_hard"] = T.TASKS["collect_hard"]  # 残す

# 上のカメラの見つけ方: 実機（realrun.py の scene.objects、12/24）と同じ決まりにする
#   大きさは 6 割違っても近い種類とみなす → 大きい物から、3cm 以内の破片は 1 つにまとめる
#   → トレイのふちから 3cm 以内は数えない（ふちが細い物に見えるため）・台座のそばも数えない
import math  # noqa: E402

from robosim import cameras, perception  # noqa: E402

_base_meas = hard._orig


def _real_measure(self):
    if self.task is None or self.task.name not in REAL_TASKS:
        return _base_meas(self)
    color, depth, T = self._shooter.shoot(self.data, "overhead")
    boxes, solid = self.fixtures()
    raw = perception.detect(color, depth, cameras.K(self.cams["overhead"]), T, 0.0, kinds=self.kind_sizes(),
                            boxes=boxes, solid=solid, min_h=0.006, tolerance=0.6)
    raw.sort(key=lambda f: -f["size_mm"][0] * f["size_mm"][1])
    found = []
    for f in raw:
        if all(math.hypot(f["position"][0] - g["position"][0], f["position"][1] - g["position"][1]) > 0.03 for g in found):
            found.append(f)
    found.sort(key=lambda f: (f["position"][0], f["position"][1]))
    self._measured, count, out = {}, {}, []
    for f in found:
        x, y, z = f["position"]
        if not (0.18 < x < 0.50 and -0.38 < y < 0.38):  # 机の上の、腕が届く辺りだけ（実機と同じ）
            continue
        if x < 0.24 and abs(y) < 0.11:  # 腕のそば
            continue
        k = f["kind"]
        name = f"{k}_{count.get(k, 0)}"
        count[k] = count.get(k, 0) + 1
        self._measured[name] = f
        in_box = None
        for b in self.task.boxes:
            hx, hy = T_.box_half(b)
            if abs(x - T_.BOXES[b]["pos"][0]) < hx and abs(y - T_.BOXES[b]["pos"][1]) < hy:
                in_box = b
        out.append(dict(name=name, kind=k, label=T_.KINDS[k]["label"], position=[round(float(v), 3) for v in (x, y, z)],
                        angle=round(f["angle_deg"]), in_box=in_box))
    return out


T_ = T
hard._orig = _real_measure

# 上のカメラのずれを collect_real にも
_meas = hard.measure_objects


def measure_objects(self):
    if self.task is not None and self.task.name in REAL_TASKS:
        os.environ["ROBOSIM_OVERHEAD_ERR"] = "1"
    return _meas(self)


S.Sim.measure_objects = measure_objects

# 測るときに除く所: トレイも（実機と同じ）
_fix = S.Sim.fixtures


def fixtures(self):
    boxes, solid = _fix(self)
    if self.task is not None and self.task.name in REAL_TASKS:
        pass  # 12/24: トレイは使わない
    return boxes, solid


S.Sim.fixtures = fixtures

# scene.boxes(): position は放す点（実機と同じ）
_boxes = S.Sim.boxes


def boxes(self):
    out = _boxes(self)
    if self.task is not None and self.task.name in REAL_TASKS:
        for b in out:
            if b["name"] in REAL_BOXES:
                ex, ey = T.BOXES[b["name"]].get("seen", (0.0, 0.0))
                b["inner_center"] = [b["position"][0] + ex, b["position"][1] + ey, b["position"][2]]
                b["position"] = [DROP[b["name"]][0] + ex, DROP[b["name"]][1] + ey, 0.0]
    return out


S.Sim.boxes = boxes

# 速さと止まる時間（実機に合わせる）
_move = A.Robot._move_to


V_TIP, STOP_S = 0.13, 3.0  # 実機 arm2（関節 0.3 rad/s、区切りなし、12/25）: 手先の速さ、1 回ごとに止まって直す時間


def _move_to(self, position, speed=0.10):
    s = self._sim
    if s.task is not None and s.task.name in REAL_TASKS:
        saved = (A.MAX_SPEED, A.HOLD_SPEED)
        A.MAX_SPEED = A.HOLD_SPEED = V_TIP
        try:
            _move(self, position, V_TIP)
        finally:
            A.MAX_SPEED, A.HOLD_SPEED = saved
        s._advance(STOP_S - 0.3)  # _move の中で 0.3 秒待つ分を引く
        return
    _move(self, position, speed)


A.Robot._move_to = _move_to

# カメラ: arm2 の実物の値（12/24 に pyrealsense2 で 640x480 の値を読んだ。realrun も 640x480 で撮る）
#   上: d435i_arm2.json の T_base_cam（12/20）。手: d405_arm2_handeye.json の T_grip_cam
ARM2_CAMS = {
    "overhead": dict(width=640, height=480, fx=609.0418, fy=608.0938, cx=318.9049, cy=250.2858,
                     T_base_cam=[[-0.022707, -0.999499, -0.022049, 0.273071], [-0.998095, 0.023929, -0.056863, 0.021703],
                                 [0.057362, 0.020716, -0.998138, 0.796159], [0, 0, 0, 1]]),
    "hand": dict(width=640, height=480, fx=392.4184, fy=391.7737, cx=317.7246, cy=232.8207,
                 T_grip_cam=[[-0.009935, -0.479485, 0.877495, -0.104574], [-0.999889, 0.014504, -0.003396, 0.009277],
                             [-0.011099, -0.877431, -0.479575, 0.098344], [0, 0, 0, 1]]),
}
from robosim import cameras as C  # noqa: E402

_load = C.load
_real_cams = {"on": False}


def load():
    cams = _load()
    if _real_cams["on"]:
        # 12/25 夜: ARM2_CAMS は arm2 の値。arm1 を選んでも arm2 のカメラの位置・向き・手の中身の値になっていた
        #（arm1 の上の写真は奥ほどずれ、手のカメラの机は 2〜5mm 低く出た）。arm1 では arms.py の arm1 の値を使う
        from robosim import arms
        if arms.current() == "arm2":
            for k, v in ARM2_CAMS.items():
                cams[k].update(v)
            # 12/25 夜: 上のカメラの位置は arms.py の値（実機 realrun が参加者に渡す T と同じ。校正に、机の上で測った
            # x_fix +0.011・y_fix +0.014 を足した値）。ARM2_CAMS の T（0.273071 / 0.021703）は、直しを足す前の値だった
            cams["overhead"]["T_base_cam"] = [list(r) for r in arms.get()["T_base_cam"]]
        else:
            a = arms.get()
            cams["overhead"]["T_base_cam"] = [list(r) for r in a["T_base_cam"]]
            cams["hand"]["T_grip_cam"] = [list(r) for r in a["T_grip_cam"]]
    return cams


C.load = load
_build_sim = S.Sim._build


def _build_real(self, task, seed):
    _real_cams["on"] = task is not None and task.name in REAL_TASKS
    try:
        return _build_sim(self, task, seed)
    finally:
        _real_cams["on"] = False


S.Sim._build = _build_real

# カメラの絵に、手先の目印（赤い点）を写さない
_shooter_init = C.Shooter.__init__


def _shooter_init2(self, *a, **k):
    _shooter_init(self, *a, **k)
    self.option.sitegroup[:] = 0


C.Shooter.__init__ = _shooter_init2
