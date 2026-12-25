"""Blender で作った見た目用のメッシュを、お菓子に貼る。当たり判定・重さ・摩擦には関係しない。

メッシュと絵は tools/blender/build.sh が assets/visual/<種類>/ に作る。
写真を貼った版（build.sh --photos）は、リポジトリの外の local_assets/visual/<種類>/ にあり、あればそちらを使う。
どちらも無ければ何もせず、今までどおりの見た目（tasks.py の簡単な形）になる。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent / "assets" / "visual"
LOCAL = Path(__file__).resolve().parents[2] / "local_assets" / "visual"  # このPCだけの写真版（git に上がらない）


@lru_cache(maxsize=None)
def folder(kind: str) -> Path | None:
    for root in (LOCAL, ROOT):
        if (root / kind / "manifest.json").exists():
            return root / kind
    return None


@lru_cache(maxsize=None)
def manifest(kind: str) -> dict | None:
    f = folder(kind)
    return json.loads((f / "manifest.json").read_text(encoding="utf-8")) if f else None


def _material(spec: mujoco.MjSpec, name: str, part: dict, texture: Path | None) -> str:
    if any(m.name == name for m in spec.materials):
        return name
    mat = spec.add_material(name=name, rgba=part.get("rgba", [1, 1, 1, 1]), specular=part.get("specular", 0.3),
                            shininess=part.get("shininess", 0.5), reflectance=part.get("reflectance", 0.0))
    if texture is not None:
        spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(texture))
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return name


def attach(spec: mujoco.MjSpec, body, kind: str, index: int, look: dict) -> bool:
    """見た目用のメッシュがあれば body に足して True を返す。無ければ何もせず False。"""
    man = manifest(kind)
    if man is None:
        return False
    where = folder(kind)
    # URDF を読むと「ファイル名から場所を取り除く」設定になり、ここの絶対パスが使えない。
    # アームのメッシュは元から名前だけなので、切っても変わらない。
    spec.strippath = False
    for part in man["parts"]:
        mesh = f"vis_{kind}_{part['name']}"
        if not any(m.name == mesh for m in spec.meshes):
            m = spec.add_mesh(name=mesh, file=str(where / part["mesh"]))
            m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # 重さは look の値。形から重さを計算させない
        textures = part.get("textures") or []
        if textures:
            ti = index % len(textures)
            mat = _material(spec, f"{mesh}_{ti}", part, where / textures[ti])
        else:
            mat = _material(spec, mesh, part, None)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, material=mat, **look)
    return True


# ---------------------------------------------------------------- 仕分け先の箱の見た目（百均の樹脂の収納ボックス風）
# 白い（少し透ける乳白の）ポリプロピレンの箱。角は丸く、上のふちに少し張り出した縁がある。
# どの箱かは、外側に貼ったラベルの札と、ふちに貼った色のテープで見分ける（実物でも貼れる形）。
# 形・内寸・当たり判定は変えない（当たり判定の形の色を変え、見た目だけの部品を足すだけ）。

PLASTIC = [0.95, 0.95, 0.93, 1.0]
PLASTIC_WALL = [0.95, 0.95, 0.94, 0.9]  # 少し透ける
PLASTIC_FLOOR = [0.9, 0.9, 0.88, 1.0]


def _label_image(text: str, color, w: int = 480, h: int = 180):
    from PIL import Image, ImageDraw

    from . import looks

    img = Image.new("RGB", (w, h), (250, 250, 247))
    d = ImageDraw.Draw(img)
    c = tuple(int(255 * v) for v in color[:3])
    d.rectangle([0, 0, w, int(h * 0.3)], fill=c)  # 上の色の帯
    d.rectangle([0, 0, w - 1, h - 1], outline=(200, 200, 196), width=3)
    looks._text(d, (w * 0.06, h * 0.36, w * 0.94, h * 0.94), text, (40, 40, 40), int(h * 0.5))
    return img


def _quat(cols) -> list[float]:
    import numpy as np

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.array(cols, float).T.flatten())
    return q.tolist()


def style_box(spec: mujoco.MjSpec, body, name: str, b: dict, hx: float, hy: float, wall: float, t: float, geoms) -> None:
    """箱（当たり判定の geoms はもう足してある）を、百均の樹脂の箱らしく見せる。"""
    from . import looks

    floor, *walls = geoms
    floor.rgba = PLASTIC_FLOOR
    for g in walls:
        g.rgba = PLASTIC_WALL
    look = dict(contype=0, conaffinity=0, mass=0, group=1)
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    lip, lh = 0.003, 0.0016  # 縁の張り出しと、縁の厚みの半分
    for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:  # 丸い角（壁の外側の角のすきまを埋める）
        body.add_geom(type=cyl, size=[t, wall / 2, 0], pos=[sx * (hx + t), sy * (hy + t), wall / 2], rgba=PLASTIC_WALL, **look)
        body.add_geom(type=cyl, size=[t + lip, lh, 0], pos=[sx * (hx + t), sy * (hy + t), wall - lh], rgba=PLASTIC, **look)
    for s in (1, -1):  # 上の縁
        body.add_geom(type=box, size=[hx + t, t + lip / 2, lh], pos=[0, s * (hy + t + lip / 2), wall - lh], rgba=PLASTIC, **look)
        body.add_geom(type=box, size=[t + lip / 2, hy + t, lh], pos=[s * (hx + t + lip / 2), 0, wall - lh], rgba=PLASTIC, **look)
    color = b["rgba"]
    mat = looks.add_material(spec, f"label_{name}", _label_image(b["label"], color), specular=0.2, shininess=0.3)
    lw, lht = min(0.035, hy * 0.75), min(0.011, wall * 0.36)
    for s in (1, -1):  # 外側の前と後ろにラベルの札（縁の下）
        x = s * (hx + 2 * t + 0.0004)
        cols = [(0, s, 0), (0, 0, 1), (s, 0, 0)]  # 札の横が箱の横、札の上が上、札の表が外向き
        body.add_geom(type=box, size=[lw, lht, 0.0003], pos=[x, 0, wall - 2 * lh - lht - 0.002],
                      quat=_quat(cols), material=mat, **look)
    tape = min(0.025, hy * 0.6)  # ふちの上の、色のテープ（上から見ても分かるように）
    body.add_geom(type=box, size=[t + lip / 2 - 0.0005, tape, 0.0003], pos=[hx + t + lip / 2, 0, wall + 0.0003], rgba=color, **look)
    body.add_geom(type=box, size=[t + lip / 2 - 0.0005, tape, 0.0003], pos=[-(hx + t + lip / 2), 0, wall + 0.0003], rgba=color, **look)


# ---------------------------------------------------------------- コーヒーロボットの作業台（合板・床・アルミフレーム）
# コーヒーロボットの実物の作業台を、形も寸法もそのまま持ってくる。
# 置き方はコーヒー側のシミュレータ（rebot_lerobot の coffee/sim/world.py の cell() と archive/mj_scene.py の _add_cell）
# と同じ: 18mm の合板（x -0.146〜0.654、y -0.608〜0.592、上面は台座の座標で z=0.028）を机の当たり判定にし、
# その 12cm 下に床、G-Fun のアルミパイプの枠（見た目）と、柱・リング・バー・カメラの当たり判定の箱。
# 形と絵は local_assets/coffee_workcell/（リポジトリに入れるかは未定）。無ければ False を返し、今までの机のまま。
# 違えてある所: コーヒー側は実物の机の傾き（約1.8度）に合わせてアームの台座を傾けているが、ここは平らのまま。

WORKCELL = Path(__file__).resolve().parents[2] / "local_assets" / "coffee_workcell"
# 役ごとの色と仕上げ（コーヒー側の CELL_LOOK と同じ）: rgba, (specular, shininess, reflectance)
CELL_LOOK = {"aluminium": ((0.80, 0.81, 0.82, 1), (0.6, 0.5, 0.08)), "black": ((0.07, 0.07, 0.08, 1), (0.2, 0.2, 0.0)),
             "vinyl_tape": ((0.03, 0.03, 0.04, 1), (0.8, 0.8, 0.0))}


def workcell_manifest() -> dict | None:
    p = WORKCELL / "meshes" / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _tiled(spec: mujoco.MjSpec, name: str, tex: str, default_tile: float, rgba, finish) -> str:
    """絵を tile [m] ごとにくり返し貼る材質（コーヒー側の _tiled_material と同じ）。絵が無ければ色だけ。"""
    png, meta = WORKCELL / "textures" / f"{tex}.png", WORKCELL / "textures" / f"{tex}.json"
    s, sh, r = finish
    if not png.exists():
        spec.add_material(name=name, rgba=list(rgba), specular=s, shininess=sh, reflectance=r)
        return name
    tile = default_tile
    if meta.exists():
        d = json.loads(meta.read_text(encoding="utf-8"))
        tile = d.get("tile") or d.get("m_per_tile") or default_tile
    spec.add_texture(name=f"{name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png))
    mat = spec.add_material(name=name, rgba=[1, 1, 1, 1], texrepeat=[1 / tile, 1 / tile], texuniform=True,
                            specular=s, shininess=sh, reflectance=r)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_tex"
    return name


def add_workcell(spec: mujoco.MjSpec, base_drop: float, friction) -> bool:
    """作業台を足す。合板が机（名前は table）になる。形が無ければ何もせず False（呼ぶ側が今までの机を置く）。

    合板の上面が、このシミュレータの机の上面 z=0 になるように置く（base_drop は使わない。呼ぶ側との形を保つために残す）。
    """
    man = workcell_manifest()
    if man is None:
        return False
    spec.strippath = False
    c = man["cell"]
    (x0, x1), (y0, y1) = c["board"]["x"], c["board"]["y"]
    t = c["board"]["thickness"]
    # 形の座標は 12/16 より前の FK（合板の上面が z=0.028）。合板の上面がこのシミュレータの机の面 z=0 になるよう下げる
    drop = c["board"]["top"]
    top = 0.0
    body = spec.worldbody.add_body(name="workcell", pos=[0, 0, -drop])
    box = mujoco.mjtGeom.mjGEOM_BOX
    board = _tiled(spec, "board_mat", "board", 0.44, (0.80, 0.66, 0.50, 1), (0.15, 0.25, 0.0))
    spec.worldbody.add_geom(name="table", type=box, size=[(x1 - x0) / 2, (y1 - y0) / 2, t / 2],
                            pos=[(x0 + x1) / 2, (y0 + y1) / 2, top - t / 2], material=board, friction=list(friction),
                            contype=1, conaffinity=3)
    floor = _tiled(spec, "room_floor_mat", "floor", 0.5, (0.30, 0.31, 0.33, 1), (0.05, 0.1, 0.0))
    body.add_geom(name="room_floor", type=box, size=[2.0, 2.0, 0.025], pos=[0.3, 0.0, c["floor_z"] - 0.025],
                  material=floor, contype=1, conaffinity=3)
    for part in man["looks"]:
        if part["role"] not in CELL_LOOK:  # 合板と床は上の箱で描く
            continue
        name = f"workcell_{part['role']}"
        m = spec.add_mesh(name=name, file=str(WORKCELL / "meshes" / part["file"]))
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        rgba, finish = CELL_LOOK[part["role"]]
        if part["role"] == "aluminium":
            mat = _tiled(spec, f"{name}_mat", "aluminium", 0.2, rgba, finish)
        else:
            mat = spec.add_material(name=f"{name}_mat", rgba=list(rgba), specular=finish[0], shininess=finish[1],
                                    reflectance=finish[2]).name
        # group 2: 画面には描くが、仮想カメラ（cameras.Shooter）の絵には描かない。上のカメラの校正値（机から 0.817m）が
        # この形のカメラ用バー（机から約 0.794m）より上にあり、描くとバーが視界をふさぐため
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=mat, contype=0, conaffinity=0, mass=0, group=2)
    # アームの台座の下の黒い ABS の板（200×140×10mm）と 4 本のボルト（コーヒー側の Blender の作業台と同じ。見た目だけ）
    d = c["board"]["top"]
    body.add_geom(type=box, size=[0.0697, 0.0997, 0.005], pos=[0, 0, d + 0.005], rgba=[0.07, 0.07, 0.08, 1],
                  contype=0, conaffinity=0, mass=0, group=1)
    for dx in (-0.045, 0.045):
        for dy in (-0.085, 0.085):
            body.add_geom(type=box, size=[0.010, 0.010, 0.001], pos=[dx, dy, d + 0.0105], rgba=[0.7, 0.7, 0.72, 1],
                          contype=0, conaffinity=0, mass=0, group=1)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.005, 0.002, 0], pos=[dx, dy, d + 0.0135],
                          rgba=[0.7, 0.7, 0.72, 1], contype=0, conaffinity=0, mass=0, group=1)
    for cb in man["collision"]:  # 柱・リング・バー・カメラ（アームや物とぶつかる。描かない）
        body.add_geom(name=f"workcell_{cb['name']}", type=box, size=cb["size"], pos=cb["pos"],
                      contype=1, conaffinity=3, group=3, rgba=[0.8, 0.8, 0.8, 0.3])
    return True


# ---------------------------------------------------------------- アームの見た目をコーヒーロボットの実物にそろえる
# 同じ B601-RS（関節・原点・軸は同じ）。コーヒー側の URDF のメッシュは高解像度（こちらのは間引いた版）なので、
# 描く形だけをそれに差し替え、色もコーヒー側の URDF とシミュレータ（mj_scene.build）と同じにする:
# 黒い部品はカメラで見える明るさへ 1.8 倍、指（PLA）は黒。当たり判定の形・質量・グリッパーの上限は変えない。
# 形は local_assets/coffee_twin/arm/RS/（メーカー由来。リポジトリには入れない）。無ければ何もしない。

COFFEE_ARM = Path(__file__).resolve().parents[2] / "local_assets" / "coffee_twin" / "arm" / "RS"
ARM_BLACK_LIFT = 1.8
FINGER_BLACK = [0.06, 0.06, 0.07, 1.0]


def _coffee_arm_colors() -> dict[str, list[float]]:
    """コーヒー側の URDF の、見た目のメッシュのファイル名 → 色。"""
    import xml.etree.ElementTree as ET

    out = {}
    for vis in ET.parse(COFFEE_ARM / "urdf" / "ReBot_Arm_RS.urdf").getroot().iter("visual"):
        mesh, color = vis.find("geometry/mesh"), vis.find("material/color")
        if mesh is not None and color is not None:
            out[Path(mesh.get("filename")).name] = [float(v) for v in color.get("rgba").split()]
    return out


def coffee_arm(spec: mujoco.MjSpec) -> bool:
    """アームの描く形を高解像度に、色をコーヒー側にそろえる（当たり判定の設定の後で呼ぶ）。形が無ければ False。"""
    if not (COFFEE_ARM / "urdf" / "ReBot_Arm_RS.urdf").exists():
        return False
    spec.strippath = False
    colors = _coffee_arm_colors()
    files = {m.name: Path(m.file).name for m in spec.meshes}
    added: dict[str, str] = {}
    for g in list(spec.geoms):
        body = g.parent.name
        if g.type != mujoco.mjtGeom.mjGEOM_MESH or g.group == 3 or not (body == "base_link" or body.startswith(("link", "gripper"))):
            continue
        fname = files.get(g.meshname)
        src = next((p for p in (COFFEE_ARM / "meshes" / "visual" / fname, COFFEE_ARM / "meshes" / "shared" / fname) if p.exists()), None)
        if src is None:
            continue
        if fname not in added:
            m = spec.add_mesh(name=f"hires_{g.meshname}", file=str(src))
            m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            added[fname] = m.name
        rgba = colors.get(fname, list(g.rgba))
        if body.startswith("gripper") and fname.startswith("pla_"):
            rgba = FINGER_BLACK
        elif max(rgba[:3]) < 0.12:
            rgba = [min(1.0, c * ARM_BLACK_LIFT) for c in rgba[:3]] + [rgba[3]]
        if g.contype or g.conaffinity:  # 指先は描く形で当たる: 当たる方は元の形のまま隠し、描く方を別に足す
            g.group = 3
            g.parent.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=added[fname], pos=g.pos, quat=g.quat,
                              rgba=rgba, contype=0, conaffinity=0, mass=0, group=1)
        else:
            g.meshname, g.rgba = added[fname], rgba
    return True
