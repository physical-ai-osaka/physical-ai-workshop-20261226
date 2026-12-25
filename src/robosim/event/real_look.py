"""試作: collect_real の見た目を、実機（arm2、12/24）の写真にそろえる。real_sim_patch の上に足す。

そろえた所（写真は calibwork/run の手のカメラ・上のカメラ）
- 机: 手のカメラで撮った、薄いベージュの木目
- お菓子: 上の面に実物の写真を貼る（ハイチュウ = 赤と黄の細い袋、チョコボール = キョロちゃんの箱、
  チロル = 黒と白の包み・虹色の文字の包み）。横の面は包みの色
- ハイチュウの大きさ: 実機の細い袋（75×18×14mm、realrun の KINDS と同じ）。※当たり判定も変わる
- 箱: 透明のプラスチック、底に格子のリブ、上のふちが外へ張り出す。色のテープと札は無し（実物に無い）
- 3つ目の箱: 実機ではアームの右手前（緑の箱の手前）に空の箱がある。ぶつかる物として置く
- トレイ: 半透明（すりガラス風）、角が丸い
- 光: 実機の部屋のように、影を弱く・全体を明るく
"""
import math
import os
import sys

import mujoco
from PIL import Image

from . import real_desk as R  # noqa: E402

from robosim import looks  # noqa: E402
from robosim import tasks as T  # noqa: E402
from robosim import visual as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")  # 机の模様、箱の底の格子（リポジトリに入っている）
# お菓子の包装のテクスチャ（assets/textures/）。ROBOSIM_EVENT_PHOTOS で別のフォルダも指定できる
TEX = os.environ.get("ROBOSIM_EVENT_PHOTOS") or os.path.join(HERE, "assets", "textures")


def _photo(f):
    p = os.path.join(TEX, f)
    return p if os.path.exists(p) else None
_on = {"v": False}

# ---- 光と色（実機の手のカメラ diag_look.jpg と同じ姿勢で撮り比べて合わせる）
E = os.environ.get
LIGHT = float(E("RL_LIGHT", "0.30"))
AMB = float(E("RL_AMB", "0.30"))
HEAD = float(E("RL_HEAD", "0.20"))
DESK_REPEAT = float(E("RL_DESK", "15"))
# 実機のカメラは青緑に写る（白いグリッパーの台が R196 G242 B236、12/24 の上のカメラ）。
# 世界の色は本来の色にして、カメラの絵にだけこの色かぶりを掛ける（下の GAIN）
CAST = [196 / 242, 1.0, 236 / 242]
DESK_GAIN = [1.052, 1.058, 1.046]  # 机の明るさ（実機の写真の机の平均に、両方のカメラで合わせた。12/25: 上 40 枚・手 10 枚の机の真ん中の値で合わせ直し、少し暗く）

# ---- お菓子
PHOTOS = {"hichew": ["hichew_0.png"], "chocoball": ["chocoball_0.png"], "tirol": ["tirol_0.png", "tirol_1.png", "tirol_2.png"],
          "chucan": ["chucan_0.png", "chucan_1.png"], "bakauke": ["bakauke_0.png"]}  # チューキャンは商品写真から（12/24）。ばかうけは実機の手のカメラの写真から（12/24 夜）
SIDE = {"hichew": [0.86, 0.72, 0.38, 1], "chocoball": [0.93, 0.78, 0.2, 1], "tirol": [0.1, 0.1, 0.11, 1],
        "chucan": [0.55, 0.78, 0.92, 1], "bakauke": [0.90, 0.80, 0.70, 1]}
SIDE_FROM_PHOTO = {"tirol"}  # 横の面の色を、上の面の写真の平均の色にする（種類ごとに包装の色が違う）
# ---- 作業台（合板・床・アルミフレーム）: コーヒーロボットの作業台と同じ寸法（イベントの机 arm2 も同じ、12/24 ユーザー確認）
#      形は event/workcell/（coffee_workcell の meshes と textures）。local_assets/coffee_workcell があれば、そちらを使う
from pathlib import Path as _Path  # noqa: E402
if not (V.WORKCELL / "meshes" / "manifest.json").exists() and (_Path(HERE) / "workcell" / "meshes" / "manifest.json").exists():
    V.WORKCELL = _Path(HERE) / "workcell"

# カルパスの大きさは collect_real のときだけ使う（ほかの課題のハイチュウは、元の大きさ・形のまま）
HICHEW_ORIG = dict(T.KINDS["hichew"])
HICHEW_REAL = dict(T.KINDS["hichew"], label="カルパス", size=[0.036, 0.0122, 0.0064], mass=0.012)


def _use_kinds(task_name):
    T.KINDS["hichew"] = HICHEW_REAL if task_name in R.REAL_TASKS else HICHEW_ORIG


from robosim import sim as _S  # noqa: E402
_sim_build = _S.Sim._build


def _build_kinds(self, task, seed):
    _use_kinds(task.name)  # 場面を作るたびに、その課題の大きさにする（見つけ方もこの大きさを使う）
    return _sim_build(self, task, seed)


_S.Sim._build = _build_kinds

_attach = V.attach


MESH = os.path.join(HERE, "mesh")  # tools/blender/make_real_sweets.py の出力（形だけ。包装のテクスチャは TEX から）


def _mesh_folder(kind):
    from pathlib import Path
    f = Path(MESH) / kind
    return f if (f / "manifest.json").exists() else None


def _mesh_manifest(kind):
    import json
    f = _mesh_folder(kind)
    if not f:
        return None
    man = json.loads((f / "manifest.json").read_text(encoding="utf-8"))
    for p in man["parts"]:  # 写真は TEX から。無ければ包装の色だけ
        files = [_photo(t) for t in p.get("textures", [])]
        if files and all(files):
            p["textures"] = files
        elif p.get("textures"):
            p.pop("textures")
            p["rgba"] = SIDE.get(kind, [0.8, 0.8, 0.8, 1])
    if kind in SIDE_FROM_PHOTO and not man.get("hit"):  # 12/25: 横の面も、その回の上の面の包装の色（ミルクは白と赤、青いのは青、TIROL は黒）
        top = next((q for q in man["parts"] if q.get("textures")), None)
        if top:
            ti = _idx[0] % len(top["textures"])
            for q in man["parts"]:
                if not q.get("textures"):
                    q["rgba"] = _photo_mean(top["textures"][ti])
                    q["name"] = "%s%d" % (q["name"], ti)  # 番号ごとに別の色（同じ名前だと最初の色が使い回される）
    return _tint(kind, man)


# 12/26: 実機の写真（arm1 の上のカメラと手のカメラ）で測った明るさに合わせる、お菓子ごとの掛け算（赤・緑・青）。
# お菓子の絵は明るめに作ってあったので、そのままだと実物の 1.2〜1.8 倍明るく写った。tirol と chocoball は写真が無く、似た物からの見立て
TINT = {
    "chucan": (0.62, 0.53, 0.54),
    "kitkat": (1.01, 0.84, 0.89),
    "arare": (0.6, 0.5, 0.42),
    "happyturn": (0.74, 0.61, 0.59),
    "hichew": (0.53, 0.47, 0.47),
    "jelly": (0.52, 0.49, 0.63),
    "okaki": (0.61, 0.5, 0.48),
    "browntwist": (0.87, 0.95, 1.1),
    "thunder": (0.8, 0.84, 0.83),
    "bakauke": (0.51, 0.42, 0.43),
    "alphabet": (0.42, 0.44, 0.58),
    "vc3000": (0.84, 0.82, 0.76),
    "caramel": (0.79, 0.76, 0.81),
    "norip": (0.85, 0.89, 1.01),
    "tirol": (0.85, 0.82, 0.8),
    "chocoball": (0.84, 0.82, 0.76),
}
YELLOW = (0.64, 0.59, 0.99)  # アームの黄緑の部品の色の掛け算


def _tint(kind, man):
    t = TINT.get(kind)
    for p in man["parts"] if t else ():
        c = p.get("rgba", [1, 1, 1, 1])
        lum = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
        if (c[3] >= 0.99 or (c[3] >= 0.6 and p.get("textures"))) and (p.get("textures") or lum >= 0.35):  # 透明な袋・光の筋・もとから黒い所はそのまま
            p["rgba"] = [c[i] * t[i] for i in range(3)] + [c[3]]
    return man


_idx = [0]


SIDE_OF = {"tirol_0.png": [0.88, 0.86, 0.86, 1]}  # ミルクの横は白（実機の手の写真）。ほかは写真の真ん中の色


def _photo_mean(f):
    import numpy as np
    if os.path.basename(f) in SIDE_OF:
        return SIDE_OF[os.path.basename(f)]
    return list(np.median(np.asarray(Image.open(f).convert("RGB"), dtype=float).reshape(-1, 3), 0) / 255) + [1]  # 真ん中の値（平均だと、ミルクが赤と黒で茶色になる）


def attach(spec, body, kind, index, look):
    _idx[0] = index
    if _on["v"] and _mesh_folder(kind):  # Blender で作った、袋・箱の形（写真つき）
        keep = V.folder, V.manifest
        V.folder, V.manifest = _mesh_folder, _mesh_manifest
        try:
            return _attach(spec, body, kind, index, look)
        finally:
            V.folder, V.manifest = keep
    if not _on["v"] or kind not in PHOTOS:
        return _attach(spec, body, kind, index, look)
    hx, hy, hz = T.KINDS[kind]["size"]
    box = mujoco.mjtGeom.mjGEOM_BOX
    files = PHOTOS[kind]
    f = files[index % len(files)]
    side = SIDE[kind]
    if kind in SIDE_FROM_PHOTO and _photo(f):  # 12/25: 横の面も、その包装の色（ミルクは白と赤、青いのは青、TIROL は黒）
        side = _photo_mean(_photo(f))
    body.add_geom(type=box, size=[hx, hy, hz], rgba=side, **look)
    name = f"photo_{kind}_{index % len(files)}"
    if not _photo(f):  # 写真が無いPC: 包装の色だけ
        return True
    if not any(m.name == name for m in spec.materials):
        looks.add_material(spec, name, Image.open(_photo(f)).convert("RGB"), specular=0.35, shininess=0.5)
    body.add_geom(type=box, size=[hx, hy, 0.0003], pos=[0, 0, hz + 0.0003], material=name, **look)
    return True


V.attach = attach

# ---- 箱: 透明・底の格子・張り出したふち
CLEAR_WALL = [0.90, 0.93, 0.95, 0.16]  # 乳白色の半透明。12/25: 0.3 では実機より白すぎた（実機は壁の向こうの机がはっきり見える）
CLEAR_LIP = [0.93, 0.95, 0.97, 0.14]  # 12/25: 0.25 は上から見た縁が実機より白く太かった
CLEAR_RIB = [0.93, 0.95, 0.97, 0.14]  # 底の格子: 実機はうっすら白い線
WALL_GLOW = float(E("RL_WALL_GLOW", "0.22"))  # 壁とふちの、光が当たらなくても見える明るさ
_style = V.style_box


def _arc(body, c, r_in, r_out, a0, z, hh, rgba, n=8, name="lip", **kw):
    """四分の一の輪（扇形のふち）を、小さな板を弧に並べて作る。c は弧の中心、a0 は始まりの角度 [度]。"""
    rm, w = (r_in + r_out) / 2, (r_out - r_in) / 2
    da = math.radians(90 / n)
    for i in range(n):
        a = math.radians(a0) + da * (i + 0.5)
        if rgba is not None:
            kw["rgba"] = rgba
        if name:
            kw["name"] = _lip_name()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[w, rm * math.tan(da / 2) * 1.08 + 0.0003, hh],
                      pos=[c[0] + rm * math.cos(a), c[1] + rm * math.sin(a), z],
                      quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)], rgba=rgba, **kw)


_lip_n = [0]


def _lip_name():
    """箱のふちの部品の名前（boxlip_…）。深さのカメラでは、ふちは必ず抜ける（basic.shoot_real。12/25 実機の手のカメラ）"""
    _lip_n[0] += 1
    return "boxlip_%d" % _lip_n[0]


QUAD = {(1, 1): 0, (-1, 1): 90, (-1, -1): 180, (1, -1): 270}  # 角ごとの、弧の始まりの角度
BOX_R = 0.022  # 上のふちの外側の、角の丸みの半径（12/26: 実機の上のカメラの写真から）


def _box_material(spec, name, rgba, emission):
    """光の当たらない壁も、実物のように白っぽく見せる（乳白色の樹脂は、中で光が散って暗くならない）。"""
    if not any(m.name == name for m in spec.materials):
        spec.add_material(name=name, rgba=rgba, emission=emission, specular=0.3, shininess=0.5)
    return name


def style_box(spec, body, name, b, hx, hy, wall, t, geoms):
    if not _on["v"]:
        return _style(spec, body, name, b, hx, hy, wall, t, geoms)
    floor, *walls = geoms
    floor.rgba = [0.97, 0.98, 1.0, 0.12]  # 12/25: 0.3 は白すぎた。 底は乳白色で、机より少し明るく見える。格子は下のリブだけ（12/24 夜の実機の写真）
    for g in walls:
        g.group = 3  # 当たり判定は四角いまま（描かない）。描くのは下の、角の丸い壁
    look = dict(contype=0, conaffinity=0, mass=0, group=1)
    side = dict(look, material=_box_material(spec, "box_wall", CLEAR_WALL, WALL_GLOW))
    rim = dict(look, material=_box_material(spec, "box_lip", CLEAR_LIP, WALL_GLOW))
    bx = mujoco.mjtGeom.mjGEOM_BOX
    lip, lh = 0.006, 0.0015
    r_in, r_wall = BOX_R - lip - 2 * t, BOX_R - lip  # 壁の内側と外側の、角の丸み
    fx, fy = hx - r_in, hy - r_in                # 角の丸みを除いた、まっすぐな所の半分
    for (sx, sy), a0 in QUAD.items():
        _arc(body, (sx * fx, sy * fy), r_in, r_wall, a0, wall / 2, wall / 2, None, name=None, **side)
        _arc(body, (sx * fx, sy * fy), r_in, BOX_R, a0, wall - lh, lh, None, **rim)
    for s in (1, -1):
        body.add_geom(type=bx, size=[fx, t, wall / 2], pos=[0, s * (hy + t), wall / 2], **side)
        body.add_geom(type=bx, size=[t, fy, wall / 2], pos=[s * (hx + t), 0, wall / 2], **side)
        body.add_geom(name=_lip_name(), type=bx, size=[fx, t + lip / 2, lh], pos=[0, s * (hy + t + lip / 2), wall - lh], **rim)
        body.add_geom(name=_lip_name(), type=bx, size=[t + lip / 2, fy, lh], pos=[s * (hx + t + lip / 2), 0, wall - lh], **rim)
    for k in (-0.6, -0.2, 0.2, 0.6):  # 底の格子のリブ（見た目だけ）: 実物は 5×5 のます目
        body.add_geom(type=bx, size=[hx, 0.0012, 0.0015], pos=[0, k * hy, 0.0035], rgba=CLEAR_RIB, **look)
        body.add_geom(type=bx, size=[0.0012, hy, 0.0015], pos=[k * hx, 0, 0.0035], rgba=CLEAR_RIB, **look)


V.style_box = style_box


# ---- 組み立ての前後で、見た目の切り替えと光
_build = R.RealTask.build


def build(self, spec, rng):
    _on["v"] = True
    try:
        for lt in spec.lights:  # 部屋の光: 影を弱く
            lt.diffuse = [0.5, 0.5, 0.49]
            lt.castshadow = False  # 実機の部屋は天井の光が広く、手のカメラの写真に影がほぼ出ない
            lt.diffuse = [LIGHT] * 3
            lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL  # 天井の光: 当たる範囲の境目を出さない
        spec.visual.headlight.ambient = [AMB] * 3
        spec.visual.headlight.diffuse = [HEAD] * 3
        desk = Image.open(os.path.join(ASSETS, "desk.png")).convert("RGB")
        # desk.png は実機の手のカメラの写真から作ったので、カメラの色かぶりを外して本来の木の色に戻す
        desk = Image.fromarray(_np.clip(_np.asarray(desk, dtype=float) / CAST * DESK_GAIN, 0, 255).astype(_np.uint8))
        for tx in spec.textures:  # 机の木目を、実物の写真に差し替える
            if tx.name in ("table", "board_mat_tex"):  # 作業台があれば、その合板の面も
                tx.file = ""  # 作業台の合板はファイルの絵なので、ファイルを外して実物の机の写真にする
                tx.nchannel = 3
                tx.width, tx.height = desk.width, desk.height
                tx.data = desk.tobytes()
        for m in spec.materials:  # 実物の机はつやが無い
            if m.name in ("table", "board_mat"):
                m.reflectance, m.specular, m.shininess = 0.0, 0.05, 0.1
                m.texrepeat = [DESK_REPEAT, DESK_REPEAT]  # 木目の細かさを実物に（1枚 ≈ 6.6cm）
        names = _build(self, spec, rng)
        _add_tape(spec)
        for g in spec.geoms:  # アームの黄緑の部品: 実機の写真は、もっと落ち着いた色（12/26）
            r, gr, bl, al = g.rgba
            if g.parent.name.startswith(("link", "gripper")) and r > 0.6 and gr > 0.7 and bl < 0.3:
                g.rgba = [r * YELLOW[0], gr * YELLOW[1], bl * YELLOW[2], al]
        # 実機の机のコンテナは青い箱の1つだけ（12/24）。空の箱は置かない
        return names
    finally:
        _on["v"] = False


R.RealTask.build = build

# ---- 机の緑のテープ（12/25 夜: 実機の机に貼った、作業する所の枠と、箱を置く所の十字。アームごとに少し違う → arms.py の tape）
TAPE_RGBA = [float(v) for v in E("RL_TAPE", "0.445,0.495,0.38").split(",")] + [1.0]  # 薄い緑のマスキングテープ。12/26: arm1 の色が落ち着いた後の写真（反射を除いて 119,144,130）に合わせた
TAPE_H = 0.00015  # 厚さの半分（見た目だけ。当たり判定なし）


def _strip(spec, name, p0, p1, width):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    half = math.hypot(dx, dy) / 2
    if half < 1e-4:
        return
    a = math.atan2(dy, dx)
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[half + width / 2, width / 2, TAPE_H],
                            pos=[(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, TAPE_H],
                            quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)], rgba=TAPE_RGBA,
                            contype=0, conaffinity=0, group=1)


def _add_tape(spec):
    from robosim import arms
    t = arms.get().get("tape")
    if not t:
        return
    c, w = t["corners"], t["width"]
    for i in range(4):
        p0, p1 = c[i], c[(i + 1) % 4]
        if i == 2 and t.get("near_gap"):  # 手前の辺（手前右 → 手前左）は、土台の所で切れている
            g0, g1 = t["near_gap"]
            def at(yv, p0=p0, p1=p1):
                f = (yv - p0[1]) / (p1[1] - p0[1])
                return (p0[0] + f * (p1[0] - p0[0]), yv)
            _strip(spec, "tape_near_r", p0, at(g0), w)
            _strip(spec, "tape_near_l", at(g1), p1, w)
            continue
        _strip(spec, "tape_%d" % i, p0, p1, w)
    if t.get("plus"):
        q = t["plus"]; (cx, cy), pw = q["center"], q["width"]
        _strip(spec, "tape_plus_x", (cx - q["len_x"] / 2 + pw / 2, cy), (cx + q["len_x"] / 2 - pw / 2, cy), pw)
        _strip(spec, "tape_plus_y", (cx, cy - q["len_y"] / 2 + pw / 2), (cx, cy + q["len_y"] / 2 - pw / 2), pw)

# ---- カメラごとの色の効き（実機の D435i と D405 で、同じ机が少し違う色に写る。写真の机の色の平均で合わせた）
from robosim import cameras as _C  # noqa: E402
import numpy as _np  # noqa: E402
# 12/26: カメラを開いて数秒後の、色が落ち着いた後の実機の写真に合わせ直した（それまでは、開いた直後の緑っぽい色だった）。
# arm1 の実機: 上のカメラ 机 125,122,120・テープ 125,149,136、手のカメラ 机 130,131,128
GAIN = {"overhead": _np.array([0.901, 0.978, 1.224]), "hand": _np.array([0.876, 1.0, 1.176])}
_shoot = _C.Shooter.shoot


def _shoot_gain(self, data, name, noise=True):
    color, depth, p = _shoot(self, data, name, noise)
    if getattr(self, "_real", False) and name in GAIN:
        color = _np.clip(color * GAIN[name], 0, 255).astype(_np.uint8)
    return color, depth, p


_C.Shooter.shoot = _shoot_gain
_C.Shooter.view_gain = lambda self, name: GAIN.get(name) if getattr(self, "_real", False) else None  # ブラウザの画面の、カメラの映像にも同じ色
_sh_init = _C.Shooter.__init__


def _sh_init_real(self, *a, **k):
    _sh_init(self, *a, **k)
    self._real = R._real_cams["on"]  # 実機の机（collect_real）を組み立てているときに作ったカメラだけ


_C.Shooter.__init__ = _sh_init_real


# ---- カルパス（kind は hichew のまま）: 平たい透明な袋の上に、丸いソーセージ。袋の両端は平たく閉じてある
# 12/25: 実機の机のカルパスは裏（黄色いラベルとバーコード）が上。写真 hichew_0.png は 12/24 夜の実機の手のカメラから切り出した裏の面。
# sim の光とカメラを通すと暗く緑寄りになったので、同じ写真の実機のラベルの色（141, 127, 37）に合うよう R×1.47 G×1.22 B×1.29 してある
#      実物（diag_look.jpg）: 袋 75×18mm、ソーセージ 長さ 55mm・太さ 12mm、袋の片側に寄っている
KP_POUCH = (0.0375, 0.009, 0.001)   # 袋の半分の大きさ（厚さ 2mm）
KP_BACK = os.environ.get("RL_KP_SIDE", "back") == "back"  # 12/25: 実機の机のカルパスは裏（黄色いラベル）が上
KP_SIDE = [0.95, 0.72, 0.14, 1.0]  # 袋の横から見える黄色（不透明にする: 半透明だと深さで「透明な物」になる）
KP_R, KP_HL, KP_OFF = 0.006, 0.0215, -0.006  # ソーセージの半径、円柱部分の長さの半分、中心のずれ（袋の長い向き）
_add_item = T._add_item


def _add_scan(spec, name, kind, xy, yaw, index, base_z, hit_boxes):
    """作ったお菓子（event/mesh/）: 見た目は Blender の形、当たり判定は長さの向きに区切った箱（重さは箱の体積で分ける）。"""
    k = T.KINDS[kind]
    body = spec.worldbody.add_body(name=name, pos=[xy[0], xy[1], base_z + k["size"][2] + 0.002],
                                   quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    body.add_freejoint()
    mu = float(os.environ.get("ROBOSIM_SNACK_FRICTION", "0.9"))
    vol = sum(h[0] * h[1] * h[2] for h in hit_boxes)
    drawn = attach(spec, body, kind, index, dict(contype=0, conaffinity=0, mass=1e-6))
    for h in hit_boxes:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=h[:3], pos=h[3:], mass=k["mass"] * h[0] * h[1] * h[2] / vol,
                      rgba=SIDE[kind], group=3 if drawn else 0, friction=[mu, 0.01, 0.001], condim=4,
                      solref=[0.02, 0.6], solimp=[0.7, 0.95, 0.004, 0.5, 2])


def _add_item_look(spec, name, kind, xy, yaw, index=0, base_z=0.0):
    hit_boxes = (_mesh_manifest(kind) or {}).get("hit") if _on["v"] else None
    if hit_boxes:
        return _add_scan(spec, name, kind, xy, yaw, index, base_z, hit_boxes)
    if not _on["v"] or kind != "hichew":
        return _add_item(spec, name, kind, xy, yaw, index, base_z)
    k = T.KINDS[kind]
    px, py, pz = KP_POUCH
    body = spec.worldbody.add_body(name=name, pos=[xy[0], xy[1], base_z + pz + 0.002],
                                   quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    body.add_freejoint()
    mu = float(os.environ.get("ROBOSIM_SNACK_FRICTION", "0.9"))
    hit = dict(friction=[mu, 0.01, 0.001], condim=4, solref=[0.02, 0.6], solimp=[0.7, 0.95, 0.004, 0.5, 2])
    bx, cap = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
    side = [0, math.sqrt(0.5), 0, math.sqrt(0.5)]  # カプセルを横に寝かせる（長い向き = 袋の x）
    g1 = body.add_geom(type=bx, size=[px, py, pz], mass=k["mass"] * 0.15, rgba=[0.95, 0.85, 0.45, 0.45], **hit)
    g2 = body.add_geom(type=cap, size=[KP_R, KP_HL, 0], pos=[KP_OFF, 0, pz + KP_R - 0.001], quat=side,
                       mass=k["mass"] * 0.85, rgba=[0.50, 0.17, 0.15, 1], **hit)
    look = dict(contype=0, conaffinity=0, mass=1e-6)
    if KP_BACK and _photo("hichew_0.png"):  # 12/25: 実機の机では裏が上。上から見るとほぼ全部が黄色いラベル
        g1.group = g2.group = 3  # 当たり判定の形は描かない（形・重さはそのまま）
        name_m = "photo_hichew_back"
        if not any(m.name == name_m for m in spec.materials):
            looks.add_material(spec, name_m, Image.open(_photo("hichew_0.png")).convert("RGB"), specular=0.3, shininess=0.4)
        top = pz + 2 * KP_R - 0.001  # ソーセージの上の面（机から約 14mm）
        body.add_geom(type=bx, size=[px, py * 0.85, (top + pz) / 2], pos=[0, 0, (top - pz) / 2], rgba=KP_SIDE, **look)  # 横（黄色）
        body.add_geom(type=bx, size=[px, py, 0.0003], pos=[0, 0, top + 0.0003], material=name_m, **look)  # 裏の印刷（実機の写真）
        return
    if attach(spec, body, kind, index, look):  # Blender の袋の形（look_mesh/hichew）
        g1.group = g2.group = 3  # 当たり判定の形は描かない
        return
    if _photo("hichew_0.png"):  # Blender の形が無いときの、写真の板
        name_m = "photo_hichew_0"
        if not any(m.name == name_m for m in spec.materials):
            looks.add_material(spec, name_m, Image.open(_photo("hichew_0.png")).convert("RGB"), specular=0.35, shininess=0.5)
        body.add_geom(type=bx, size=[px, py, 0.0003], pos=[0, 0, pz + 0.0003], material=name_m, **look)  # 袋の印刷（写真）
        body.add_geom(type=cap, size=[KP_R + 0.0006, KP_HL, 0], pos=[KP_OFF, 0, pz + KP_R - 0.001], quat=side,
                      rgba=[1, 1, 1, 0.18], **look)  # ソーセージを包む、透明な袋のつや


T._add_item = _add_item_look


# ---- 新しいお菓子（12/24 ネットで調べた大きさ。買ったら測って直す）
#   チューキャン（明治チューインガム）: 1袋 約 5.6×8.2×1cm、13g（festival-online の商品ページ）
#   ばかうけ（栗山米菓、2枚入りの小袋）: 1袋 約 23g。透明な細長い袋（katemita.com の写真で長さ:幅 ≈ 2:1）、
#   せんべい 1枚 約 9cm → 10×5.2×1.2cm と見積もり。12/24 の実機の上の写真で測ると、袋の長さは約 12.5cm（チロルで写真の大きく出る分を確かめて引いた）→ 12.5×5.2×1.2cm
# 12/24 夜の実機の手のカメラ（10 か所）で、まわりの机からの高さを測った: チューキャン 約 15.5mm（袋がふくらむ）、チロル 約 14mm
T.KINDS["tirol"]["size"] = [0.0152, 0.015, 0.0063]  # 12/26: 写真 6 枚から（底 30mm、上 27mm、高さ 12.6mm）
T.KINDS["chocoball"]["size"] = [0.0473, 0.0235, 0.01075]  # 12/26: 写真から 94.6×47×21.5mm
T.KINDS["chucan"] = dict(label="チューキャン", size=[0.041, 0.0287, 0.0075], mass=0.013, long=True,
                         colors=[[0.30, 0.68, 0.92, 1], [0.55, 0.30, 0.70, 1]], parts=[], wrap=True)
T.KINDS["bakauke"] = dict(label="ばかうけ", size=[0.0603, 0.0295, 0.0059], mass=0.023, long=True,
                          colors=[[0.95, 0.55, 0.15, 1], [0.20, 0.45, 0.80, 1]], parts=[], wrap=True)
# 12/25 夕に足したお菓子 8 種類（event/new_sweets.py。大きさは見当で、実物を測って直す）
from robosim.event import new_sweets as _NS  # noqa: E402
for _k, _v in _NS.KINDS.items():
    T.KINDS[_k] = dict(label=_v["label"], size=list(_v["size"]), mass=_v["mass"], long=_v["long"],
                       colors=_v["colors"], parts=[], wrap=True)
    SIDE[_k] = _v["side"]
# 机に置くお菓子と数（RL_ITEMS で変えられる。例: "hichew:3,chocoball:3,tirol:3,bakauke:2,chucan:2"）
# 12/26: 16 種類を作った。回ごと（seed ごと）に PICK の範囲で個数を決め、16 種類から選んで置く（同じ種類は 2 個まで）。
# 1 箱では 22 個まで置ける（24 個は 10 回に 2 回失敗）。置けなければ 1 個ずつ減らす
# RL_ITEMS を指定したときは、選ばずに全部置く
PICK = (18, 22)
PICK_TWO = (16, 19)  # 箱が 2 つの課題は、机がせまいので少し少なく（20 個以上は、置き場所を探すのに時間がかかる）
ITEMS = [(k, int(n)) for k, n in (p.split(":") for p in os.environ.get(
    "RL_ITEMS", "hichew:1,chocoball:1,tirol:1,norip:1,kitkat:1,caramel:1,alphabet:1,happyturn:1,thunder:1,jelly:1,"
                "vc3000:1,arare:1,browntwist:1,okaki:1,bakauke:1,chucan:1").split(","))]
_task = T.TASKS["collect_real"]
_task.items = [k for k, n in ITEMS for _ in range(n)]
_task.rule = {k: "blue_box" for k in _task.items}
if "RL_ITEMS" not in os.environ:
    _task.extra["pick"] = PICK
# 12/25 夜: 早く終わったチームの次の課題 collect_sort。同じお菓子を、箱 2 つ（左右に並べたミニコンテナ）に分ける。
# 左の箱（choco_box）にチョコ、右の箱（other_box）にチョコ以外。正しい箱は 1 個 +1 点、反対の箱は 1 個 -1 点、机に残すと 0 点。
# どれがチョコかは、写真（色・形・大きさ）から自分たちで見分ける
CHOCO = ("tirol", "chocoball", "kitkat", "alphabet", "thunder")
from dataclasses import replace as _replace  # noqa: E402
T.TASKS["collect_sort"] = _replace(
    _task, name="collect_sort",
    description="collect_real と同じお菓子を、机の十字のテープを中心に左右に並べた 2 つの箱（同じミニコンテナ）に分ける（5分）。"
                "左の箱（choco_box）にチョコ（チロルチョコ・チョコボール・キットカット・アルファベットチョコ・ブラックサンダー）、"
                "右の箱（other_box）にチョコ以外。正しい箱に入れたら 1 個 +1 点、反対の箱は 1 個 -1 点、机に残すと 0 点。",
    items=list(_task.items), rule={k: ("choco_box" if k in CHOCO else "other_box") for k in set(_task.items)},
    extra=dict(_task.extra, penalty=True, boxes=["choco_box", "other_box"],
               **({"pick": PICK_TWO} if "pick" in _task.extra else {})))
# 12/26: 早く終わったチームの次の課題 tower。collect_real と同じように、いろいろなお菓子を 18〜22 個置く。箱は使わない。
# 平らで積みやすい 3 種類は、回によって運の差が出ないように、必ず 3 個ずつ入れる
STACK = ("chocoball", "vc3000", "tirol")
T.TASKS["tower"] = R.TowerTask(
    "tower",
    "お菓子を積んで、できるだけ高い塔を作る（5分）。机には collect_real と同じように、いろいろなお菓子が 18〜22 個ある。"
    "そのうち、平らで積みやすいチョコボール・のど飴の箱・チロルチョコは、必ず 3 個ずつある。どれを積んでもよい。"
    "箱は無い。塔を作る場所の目印は、机の緑の十字のテープ（ほかの場所でもよい）。終わったときに立っている、いちばん高い塔の高さで比べる。"
    "グリッパが触れている物は数えない。",
    list(dict.fromkeys(_task.items)), {},
    extra=dict(timed=True, time_limit=300.0, boxes=[], settle=10.0, pick=PICK, stack=[k for k in STACK for _ in range(3)]))
