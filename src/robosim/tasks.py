"""課題の定義。課題を足すときは Task を1つ作って TASKS に登録する。

机の上面が z=0、アームの土台が原点、アームの正面が +x、左が +y。単位はメートル。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import os

import numpy as np

from . import looks, visual

# お菓子の種類ごとの形。課題で使うのは hichew・chocoball・ramune・tirol。
# bar・candy は課題からは外してある（形だけ残す）。
#size は当たり判定に使う箱の半分の辺 [m]、mass は重さ [kg]。
# 大きさと重さは記憶による仮の値で、実物を測って直す（2026-12-16 時点）。
#   long: 細長い物。つかむときは短い辺をはさむ必要がある
#   colors: 包み紙の色。同じ種類でも1つずつ色を変える
#   parts: 見た目だけの部品（当たり判定なし）。(半分の辺, 中心の位置, 色番号か色)
_WHITE = [0.97, 0.95, 0.9, 1]
_GOLD = [0.86, 0.68, 0.2, 1]
KINDS = {
    "tirol": dict(
        label="チロルチョコ", size=[0.015, 0.015, 0.006], mass=0.010, long=False,
        colors=[[0.5, 0.25, 0.12, 1], [0.8, 0.12, 0.14, 1], [0.95, 0.8, 0.25, 1]],
        parts=[([0.0115, 0.0115, 0.0003], [0, 0, 0.0061], _WHITE), ([0.007, 0.007, 0.0003], [0, 0, 0.0064], 0)],
    ),
    "bar": dict(
        label="ブラックサンダー", size=[0.0525, 0.018, 0.0075], mass=0.022, long=True,
        colors=[[0.08, 0.08, 0.09, 1]],
        parts=[
            ([0.03, 0.013, 0.0003], [0, 0, 0.0076], _GOLD),
            ([0.022, 0.005, 0.0003], [0, 0, 0.0079], [0.75, 0.1, 0.1, 1]),
            ([0.004, 0.019, 0.0012], [0.0565, 0, 0], 0),  # 袋の両端の、平らに閉じた所
            ([0.004, 0.019, 0.0012], [-0.0565, 0, 0], 0),
        ],
    ),
    # ここから3つは、厚みのある候補（2026-12-16 に仮の寸法で追加。買って測って直す）
    "hichew": dict(
        label="ハイチュウ", size=[0.052, 0.011, 0.010], mass=0.058, long=True,
        colors=[[0.75, 0.12, 0.2, 1], [0.35, 0.65, 0.2, 1], [0.5, 0.25, 0.6, 1]],
        parts=[], wrap=True,
    ),
    "chocoball": dict(
        # 12/16 実物を手のカメラの深度で測った値（寝かせて 99×52×22mm）
        label="チョコボール", size=[0.0495, 0.026, 0.011], mass=0.035, long=True,
        colors=[[0.93, 0.75, 0.15, 1]],
        parts=[], wrap=True,
    ),
    "ramune": dict(
        label="ラムネのボトル", shape="cylinder", size=[0.017, 0.048, 0], mass=0.040, long=False,
        colors=[[0.55, 0.82, 0.8, 1]],
        parts=[], bottle=True,
    ),
    # ---- ここから動画用（ホームページの写真調の動画。参加者の課題には出さない。寸法は実物の見当） ----
    # 寿司のネタ: 薄い切り身（7mm）。見た目は Blender で作る（tools/film/film.py）
    "candy": dict(
        label="あめ", size=[0.011, 0.011, 0.011], mass=0.006, long=False,
        colors=[[0.9, 0.3, 0.55, 1], [0.3, 0.7, 0.85, 1]],
        parts=[([0.003, 0.009, 0.006], [0.014, 0, 0], 0), ([0.003, 0.009, 0.006], [-0.014, 0, 0], 0)],
    ),
}

# 箱（内側の半分の大きさと壁の高さ）
BOX_HALF = (0.08, 0.08)
BOX_WALL = 0.03
BOXES = {
    "blue_box": dict(pos=(0.28, 0.33), rgba=[0.2, 0.45, 0.8, 1], label="青い箱"),
    "green_box": dict(pos=(0.28, -0.33), rgba=[0.25, 0.65, 0.35, 1], label="緑の箱"),
    # 3種類に仕分ける課題の、3つ目の箱（アームの正面の奥。小さい物用）
    "yellow_box": dict(pos=(0.47, 0.0), rgba=[0.92, 0.75, 0.2, 1], label="黄色い箱", half=(0.045, 0.08)),
    # 動画用（3D プリンタ）: できた部品を入れるトレイ
}


def box_half(name: str) -> tuple[float, float]:
    return BOXES[name].get("half", BOX_HALF)


def box_wall(name: str) -> float:
    return BOXES[name].get("wall", BOX_WALL)

# お菓子をばらまく範囲
AREA_X = (0.19, 0.35)  # これより遠くは腕が伸びきって、つかみ損ねが増える
AREA_Y = (-0.10, 0.10)


def _add_item(spec: mujoco.MjSpec, name: str, kind: str, xy, yaw: float, index: int = 0, base_z: float = 0.0) -> None:
    k = KINDS[kind]
    color = k["colors"][index % len(k["colors"])]
    cyl = k.get("shape") == "cylinder"  # 円柱は立てて置く。size は [半径, 高さの半分, 0]
    body = spec.worldbody.add_body(
        name=name,
        pos=[xy[0], xy[1], base_z + (k["size"][1] if cyl else k["size"][2]) + 0.002],
        quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
    )
    body.add_freejoint()
    box = mujoco.mjtGeom.mjGEOM_BOX
    # 摩擦: 既定 0.9。本物の紙箱は 0.3〜0.5 くらい（12/16 の見立て）。ROBOSIM_SNACK_FRICTION で変えて試せる
    mu = float(os.environ.get("ROBOSIM_SNACK_FRICTION", "0.9"))
    hit = body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER if cyl else box, size=k["size"], rgba=color, mass=k["mass"], friction=[mu, 0.01, 0.001],
                        condim=4, solref=[0.02, 0.6], solimp=[0.7, 0.95, 0.004, 0.5, 2])
    look = dict(contype=0, conaffinity=0, mass=1e-6)  # 見た目だけの部品
    if visual.attach(spec, body, kind, index, look):  # Blender で作った見た目があれば、それを使う
        hit.group = 3  # 当たり判定の形は描かない（当たり判定・重さはそのまま）
        return
    for size, pos, rgba in k["parts"]:
        body.add_geom(type=box, size=size, pos=pos, rgba=color if rgba == 0 else rgba, **look)
    if k.get("wrap"):  # 上の面に、包装の絵を貼った薄い板をのせる
        hx, hy, hz = k["size"]
        ci = index % len(k["colors"])
        img = looks.label_image(kind, k["label"], color, 512, max(64, int(512 * hy / hx)))
        mat = looks.add_material(spec, f"wrap_{kind}_{ci}", img, specular=0.4, shininess=0.6)
        body.add_geom(type=box, size=[hx, hy, 0.0003], pos=[0, 0, hz + 0.0003], material=mat, **look)
    if k.get("bottle"):  # 透けた胴、巻いたラベル、細い首、白いふた
        r, hh = k["size"][0], k["size"][1]
        cyl = mujoco.mjtGeom.mjGEOM_CYLINDER
        band = looks.add_material(spec, "ramune_band", looks.band_image(k["label"], [0.2, 0.6, 0.75]), specular=0.3, shininess=0.5)
        body.add_geom(type=cyl, size=[r + 0.0004, 0.016, 0], pos=[0, 0, -0.004], material=band, **look)
        body.add_geom(type=cyl, size=[r * 0.62, 0.006, 0], pos=[0, 0, hh + 0.006], rgba=color, **look)
        body.add_geom(type=cyl, size=[r * 0.74, 0.005, 0], pos=[0, 0, hh + 0.016], rgba=_WHITE, **look)


def _add_box(spec: mujoco.MjSpec, name: str) -> None:
    b = BOXES[name]
    cx, cy = b["pos"]
    hx, hy = box_half(name)
    wall = box_wall(name)
    t = 0.004  # 壁の厚みの半分
    body = spec.worldbody.add_body(name=name, pos=[cx, cy, 0])
    box = mujoco.mjtGeom.mjGEOM_BOX
    geoms = [body.add_geom(type=box, size=[hx, hy, 0.001], pos=[0, 0, 0.001], rgba=b["rgba"])]
    for sx, sy, px, py in [
        (hx + t, t, 0, hy + t),
        (hx + t, t, 0, -hy - t),
        (t, hy + t, hx + t, 0),
        (t, hy + t, -hx - t, 0),
    ]:
        geoms.append(body.add_geom(type=box, size=[sx, sy, wall / 2], pos=[px, py, wall / 2], rgba=b["rgba"]))
    visual.style_box(spec, body, name, b, hx, hy, wall, t, geoms)  # 見た目だけ、百均の樹脂の箱らしくする


def _discs(kind: str, xy, yaw: float, gap: float):
    """物を、長い辺に沿って並べた円の集まりとみなす（重なりを調べるため）。"""
    k = KINDS[kind]
    if k.get("shape") == "cylinder":
        return [(np.asarray(xy), k["size"][0] + gap / 2 + 0.02)]  # 立っている物は手が当たりやすいので、広めにあける
    half_long, half_short = max(k["size"][:2]), min(k["size"][:2])
    n = max(1, int(np.ceil(half_long / half_short)))
    along = np.array([np.cos(yaw), np.sin(yaw)]) * (half_long - half_short)
    return [(np.asarray(xy) + along * f, half_short * 1.2 + gap / 2) for f in np.linspace(-1, 1, 2 * n - 1)]


def _scatter(rng: np.random.Generator, kinds: list[str], area=None, gap: float = 0.0):
    """重ならないように、置く場所と向きを決める。gap は物と物のあいだにあける幅 [m]。

    場所が足りないときは、あける幅を少しずつ狭めてやり直す。
    """
    ax, ay = area or (AREA_X, AREA_Y)
    for attempt in range(240):
        if attempt and attempt % 30 == 0:
            gap *= 0.8
        placed: list[list] = []
        out = []
        for kind in kinds:
            for _ in range(300):
                p = np.array([rng.uniform(*ax), rng.uniform(*ay)])
                yaw = rng.uniform(-np.pi / 2, np.pi / 2)
                discs = _discs(kind, p, yaw, gap)
                if all(np.linalg.norm(c - c2) >= r + r2 for c, r in discs for other in placed for c2, r2 in other):
                    placed.append(discs)
                    out.append((p, yaw))
                    break
            else:
                break
        if len(out) == len(kinds):
            return out
    raise RuntimeError("お菓子を置く場所が足りません")


# 低レベルモードの置き方の難しさ（seed で変わる）。数はあとで変えられる
# 寄せて置く置き方（event/real_desk.py が使う）
LEVELS = {
    1: dict(area=((0.20, 0.32), (-0.12, 0.12)), gap=0.04, yaw_spread=0.3, touching=0),   # 離して、アームから見て縦向き
    2: dict(area=((0.19, 0.33), (-0.13, 0.13)), gap=0.015, yaw_spread=None, touching=0),  # 向きはばらばら、近め
    3: dict(area=((0.19, 0.34), (-0.14, 0.14)), gap=0.0, yaw_spread=None, touching=2),     # くっついた組が 2 つ、斜め
}


def _layout(rng: np.random.Generator, kinds: list[str], level: int, avoid=None, area=None):
    """低レベルモードの置き方。level 3 は、2 つが長い辺どうしで（2mm あけて）くっついた組を作る。"""
    L = dict(LEVELS[level])
    if area is not None:
        L["area"] = area
    split = 0.0
    full = L["area"]  # 範囲の中かを確かめる、もとの範囲
    if avoid is not None:  # 避ける所（タワーの場所）の左右に分けて置く: y を真ん中で切り開く
        split = avoid["half"][1] + 0.045
        (x0, x1), (y0, y1) = L["area"]
        L["area"] = ((x0, x1), (y0 + split, y1 - split))
    for _ in range(400):
        spots = _scatter(rng, kinds, L["area"], L["gap"] if L["gap"] > 0 else 0.01)
        if split:
            spots = [(np.array([p[0], p[1] + np.sign(p[1] or 1.0) * split]), y) for p, y in spots]
        if L["yaw_spread"] is not None:
            spots = [(p, float(np.arctan2(p[1], p[0]) + rng.uniform(-L["yaw_spread"], L["yaw_spread"]))) for p, _ in spots]
        spots = [list(sp) for sp in spots]
        ok = True
        used: set[int] = set()
        for _pair in range(L["touching"]):
            free = [i for i in range(len(kinds)) if i not in used and KINDS[kinds[i]].get("shape") != "cylinder"]
            if len(free) < 2:
                break
            a, b = rng.choice(free, 2, replace=False)
            used |= {int(a), int(b)}
            pa, ya = spots[a]
            yb = ya + rng.uniform(-0.15, 0.15)
            side = np.array([-np.sin(ya), np.cos(ya)]) * rng.choice([-1, 1])
            wa, wb = min(KINDS[kinds[a]]["size"][:2]), min(KINDS[kinds[b]]["size"][:2])
            spots[b] = [pa + side * (wa + wb + 0.002) + np.array([np.cos(ya), np.sin(ya)]) * rng.uniform(-0.01, 0.01), yb]
        # くっつけた物が、ほかの物と重なっていないか・範囲の中か・避ける所（タワーの場所）に掛かっていないか
        for i in range(len(kinds)):
            p = spots[i][0]
            if avoid is not None:
                (cx, cy), (hx, hy) = avoid["center"], avoid["half"]
                for c, r in _discs(kinds[i], p, spots[i][1], 0.0):
                    if abs(c[0] - cx) < hx + r + 0.02 and abs(c[1] - cy) < hy + r + 0.02:
                        ok = False
            if not (full[0][0] - 0.02 <= p[0] <= full[0][1] + 0.02 and full[1][0] - 0.02 <= p[1] <= full[1][1] + 0.02):
                ok = False
            for j in range(i + 1, len(kinds)):
                if {i, j} <= used and np.linalg.norm(spots[i][0] - spots[j][0]) < 0.06:
                    continue  # 組の相手どうしは、くっついていてよい
                for c, r in _discs(kinds[i], spots[i][0], spots[i][1], 0.004):
                    for c2, r2 in _discs(kinds[j], spots[j][0], spots[j][1], 0.004):
                        if np.linalg.norm(c - c2) < r + r2:
                            ok = False
        if ok:
            return [(np.asarray(p), float(y)) for p, y in spots]
    raise RuntimeError("お菓子を置く場所が足りません")


@dataclass
class Task:
    name: str
    description: str
    items: list[str]  # 並べるお菓子の種類（重複あり）
    rule: dict[str, str]  # 種類 -> 入れる箱の名前
    extra: dict = field(default_factory=dict)

    @property
    def boxes(self) -> list[str]:
        return self.extra.get("boxes", ["blue_box", "green_box"])

    def build(self, spec: mujoco.MjSpec, rng: np.random.Generator) -> list[str]:
        for box in self.boxes:
            _add_box(spec, box)
        names = []
        counts: dict[str, int] = {}
        spots = _scatter(rng, self.items, self.extra.get("area"), self.extra.get("gap", 0.03))
        places, yaws = [s[0] for s in spots], [s[1] for s in spots]
        for kind, xy, yaw in zip(self.items, places, yaws):
            counts[kind] = counts.get(kind, 0) + 1
            name = f"{kind}_{counts[kind]}"
            base_z = 0.0
            _add_item(spec, name, kind, xy, yaw, counts[kind] - 1, base_z=base_z)
            names.append(name)
        return names

    def _points_score(self, where: dict[str, str | None]) -> dict:
        """時間で区切る課題の結果: 決まった箱に入った数（点数は付けない。取れた数だけ数える）。"""
        got, wrong, left = [], [], []
        for name, b in where.items():
            kind = name.rsplit("_", 1)[0]
            if b is None:
                left.append(name)
            elif b == self.rule.get(kind):
                got.append(name)
            else:
                wrong.append(name)
        out = dict(correct=len(got), total=len(where), success=False, wrong_box=sorted(wrong), not_in_box=sorted(left),
                   count=len(got))
        if self.extra.get("penalty"):  # 決まった物でない物を入れたら 1 個 -1 点（collect_sort: 反対の箱）
            out.update(points=len(got) - len(wrong), wrong_count=len(wrong))
        return out

    def score(self, where: dict[str, str | None]) -> dict:
        """where: お菓子の名前 -> 入っている箱の名前（箱の外なら None）"""
        if self.extra.get("timed"):
            return self._points_score(where)
        correct, wrong, left = [], [], []
        for name, box in where.items():
            kind = name.rsplit("_", 1)[0]
            want = self.rule.get(kind)
            if box is None:
                (left if want else correct).append(name)
            elif box == want:
                correct.append(name)
            else:
                wrong.append(name)
        total = len(where)
        return dict(
            correct=len(correct),
            total=total,
            success=len(correct) == total,
            wrong_box=sorted(wrong),
            not_in_box=sorted(left),
        )


# 課題 collect は、イベントの課題 collect_real の土台（event/hard.py・real_desk.py）。一覧には出さない（event/__init__.py）
TASKS: dict[str, Task] = {
    t.name: t
    for t in [
        Task(
            "collect",
            "チームで取り組む課題（決まりは仮）。3分のあいだに、お菓子を種類ごとの箱へ集める。ハイチュウは青い箱（blue_box）、"
            "チョコボールは緑の箱（green_box）、チロルチョコは黄色い箱（yellow_box）。決まった箱に入れたら1個1点、"
            "同じ種類を3個そろえると +3点、全種類を1個ずつそろえると +3点。3個ずつ、間をあけてばらばらに置いてある。",
            ["hichew"] * 3 + ["chocoball"] * 3 + ["tirol"] * 3,
            {"hichew": "blue_box", "chocoball": "green_box", "tirol": "yellow_box"},
            extra=dict(timed=True, time_limit=180.0, boxes=["blue_box", "green_box", "yellow_box"],
                       area=((0.18, 0.32), (-0.12, 0.12)), gap=0.02),
        ),
    ]
}
