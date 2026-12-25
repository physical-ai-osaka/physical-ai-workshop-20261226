"""Blender で、実機の机のお菓子（collect_real）の見た目用メッシュを作る。当たり判定・重さには関係しない。

使い方（Blender 4.2）:
  blender -b --factory-startup --python tools/blender/make_real_sweets.py -- --tex <写真のフォルダ> --out <書き出す先> [--only 種類,種類]

- 袋のお菓子（カルパス・チューキャン・ばかうけ）は、ふくらんだビニール袋の形にする。
  両端は平たく閉じたシール（細かい波のギザギザ）、真ん中は中身の形でふくらみ、表面に細かいしわ。
- チロルはフィルムで包んだ角の丸い四角（上が少し張ってふくらむ）、チョコボールは角の丸い紙箱。
- 写真（real_look_patch の look_tex）を上から貼る（横の面は、写真のふちの色がのびる）。
- 寸法は当たり判定（real_look_patch の KINDS と、カルパスの袋・ソーセージ）と同じ。物の中心が原点、+z が上、メートル。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = dict(zip(argv[::2], argv[1::2]))
    return Path(a["--tex"]), Path(a["--out"])


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _object(name, me):
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def export_obj(ob, path: Path) -> None:
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True, export_materials=False, export_uv=True,
                          export_normals=True, export_triangulated_mesh=True, apply_modifiers=True,
                          forward_axis="Y", up_axis="Z")


def noise(x, y, scale, seed):
    """なめらかな値のノイズ（しわ用）。-1〜1 くらい。"""
    rng = np.random.default_rng(seed)
    g = rng.uniform(-1, 1, (64, 64))
    fx, fy = x / scale, y / scale
    i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - i, fy - j
    sx, sy = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    G = lambda a, b: g[a % 64, b % 64]  # noqa: E731
    return (G(i, j) * (1 - sx) * (1 - sy) + G(i + 1, j) * sx * (1 - sy) + G(i, j + 1) * (1 - sx) * sy + G(i + 1, j + 1) * sx * sy)


def smooth01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- ビニール袋


def pouch(name, hx, hy, z_bottom, top_fn, bottom_fn, seal, seed, nu=120, nv=56, pinch=0.0):
    """袋の形。上の面 z = top_fn(x, y)、下の面 z = bottom_fn(x, y)。両端 |x| > hx - seal は平たいシール。

    上と下の面は、ふち（袋の折り目とシール）でつなぐ。絵は上から (x, y) で貼る（下の面も同じ写真）。
    """
    us = np.linspace(-1, 1, nu)
    vs = np.linspace(-1, 1, nv)
    U, V = np.meshgrid(us, vs, indexing="ij")
    X, Y = U * hx, V * hy
    end = smooth01((hx - np.abs(X)) / seal)          # 0 = シールの中、1 = 袋のふくらみ
    if pinch:  # 両端をねじった包み（ハッピーターン）: シールの所ほど細くしぼる
        Y = Y * (1 - pinch * (1 - end))
    side = (1 - np.abs(V) ** 2.2) ** 0.55             # 横のふち（折り目）に向かって薄くなる
    pillow = end * side
    crimp = 0.00022 * np.sign(np.sin(np.abs(X) * 2 * math.pi / 0.0014)) * (1 - end) * (np.abs(V) < 0.97)  # シールの波
    wrinkle = 0.00025 * noise(X * 1000, Y * 1000, 3.5, seed) * pillow
    mid = z_bottom + 0.0006                           # シールの高さ（下に置いたときの平らな所）
    top = mid + 0.0003 + np.maximum(top_fn(X, Y) - mid, 0) * pillow + crimp + wrinkle
    bot = mid - 0.0003 - np.maximum(mid - bottom_fn(X, Y), 0) * pillow - crimp
    # ふち（u か v の端）は上と下を同じ高さにして閉じる
    edge = np.zeros_like(U, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    top[edge] = bot[edge] = mid
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UV")
    grids = []
    for Z in (top, bot):
        grids.append([[bm.verts.new((float(X[i, j]), float(Y[i, j]), float(Z[i, j]))) for j in range(nv)] for i in range(nu)])
    # ふちの点は 1 つにまとめる（下の面のふちを上の面の点に置きかえる）
    for i in range(nu):
        for j in range(nv):
            if edge[i, j]:
                bm.verts.remove(grids[1][i][j])
                grids[1][i][j] = grids[0][i][j]
    for k, g in enumerate(grids):
        for i in range(nu - 1):
            for j in range(nv - 1):
                q = [g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j + 1]]
                if k == 1:
                    q = q[::-1]  # 下の面は外向き（下向き）
                f = bm.faces.new(q)
                for lp in f.loops:
                    x, y = lp.vert.co.x, lp.vert.co.y
                    lp[uvl].uv = (0.5 + 0.5 * x / hx, 0.5 + 0.5 * y / hy)
    # 面の向きは作るときの順で決める（recalc_face_normals はこの形を裏返しにそろえた）
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    return _object(name, me)


# ---------------------------------------------------------------- 角の丸い箱（チロル、チョコボール）


def soft_box(name, hx, hy, hz, bevel, dome=0.0, seed=0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * 2 * hx, v.co.y * 2 * hy, v.co.z * 2 * hz))
    bmesh.ops.bevel(bm, geom=list(bm.verts) + list(bm.edges), offset=bevel, segments=4, affect="EDGES", profile=0.5)
    big = [e for e in bm.edges if e.calc_length() > 2.5 * bevel]
    bmesh.ops.subdivide_edges(bm, edges=big, cuts=12, use_grid_fill=True)
    for v in bm.verts:  # 上の面をフィルムの張りで少しふくらませる
        if v.co.z > hz * 0.5 and dome:
            fx, fy = 1 - (v.co.x / hx) ** 2, 1 - (v.co.y / hy) ** 2
            v.co.z += dome * max(fx, 0) * max(fy, 0) + 0.00012 * noise(np.array(v.co.x * 1000), np.array(v.co.y * 1000), 3.0, seed)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    uvl = bm.loops.layers.uv.new("UV")
    for f in bm.faces:
        for lp in f.loops:
            x, y = lp.vert.co.x, lp.vert.co.y
            lp[uvl].uv = (min(max(0.5 + 0.5 * x / hx, 0.004), 0.996), min(max(0.5 + 0.5 * y / hy, 0.004), 0.996))
    # 上の面（写真を貼る）と、横・下の面（包装の色だけ）に分ける
    obs = []
    for keep_top in (True, False):
        b2 = bm.copy()
        b2.normal_update()
        drop = [f for f in b2.faces if (f.normal.z > 0.5) != keep_top]
        bmesh.ops.delete(b2, geom=drop, context="FACES")
        me = bpy.data.meshes.new(f"{name}_{'top' if keep_top else 'side'}")
        b2.to_mesh(me)
        b2.free()
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(40))
        obs.append(_object(me.name, me))
    bm.free()
    return obs


# ---------------------------------------------------------------- 1つずつ


def part(name, mesh, textures, specular, shininess):
    return {"name": name, "mesh": mesh, "textures": textures, "specular": specular, "shininess": shininess}


def make_karupasu(tex, out):
    # 当たり判定（real_look_patch の KP_*）: 袋 75×18×2mm、ソーセージ 半径 6mm・円柱部分 ±21.5mm、中心 x -6mm、z +6mm
    hx, hy, r, hl, off, cz = 0.0375, 0.009, 0.006, 0.0215, -0.006, 0.006

    def top(X, Y):
        dx = np.maximum(np.abs(X - off) - hl, 0)
        d2 = dx * dx + Y * Y
        return np.where(d2 < r * r, cz + np.sqrt(np.maximum(r * r - d2, 0)), -1)

    def bottom(X, Y):
        return np.full_like(X, -0.0009)

    ob = pouch("karupasu", hx, hy, -0.001, top, bottom, seal=0.007, seed=3)
    export_obj(ob, out / "pouch.obj")
    return [part("pouch", "pouch.obj", ["hichew_0.png"], 0.55, 0.7)]


def make_chucan(tex, out):
    hx, hy, hz = 0.041, 0.028, 0.005
    lumps = [(-0.014, -0.008), (-0.012, 0.010), (0.006, -0.006), (0.010, 0.011), (-0.001, 0.002)]

    def top(X, Y):
        z = np.full_like(X, hz * 0.55)
        for cx, cy in lumps:  # 中のキャンディが袋を押し上げる
            z = np.maximum(z, hz * 0.55 + 0.0045 * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * 0.006 ** 2)))
        return np.minimum(z, hz)

    def bottom(X, Y):
        return np.full_like(X, -hz)

    ob = pouch("chucan", hx, hy, -hz, top, bottom, seal=0.006, seed=5)
    export_obj(ob, out / "pouch.obj")
    return [part("pouch", "pouch.obj", ["chucan_0.png", "chucan_1.png"], 0.6, 0.75)]


def make_bakauke(tex, out):
    hx, hy, hz = 0.050, 0.026, 0.006
    # 写真の絵のせんべいの楕円（bakauke_0.png の 56..456 × 54..214 / 512×266）に合わせて、袋をふくらませる
    ex, ey, ea, eb = -0.050 + 0.1 * 256 / 512, 0.026 - 0.052 * 134 / 266, 0.1 * 200 / 512, 0.052 * 80 / 266

    def top(X, Y):
        e = 1 - ((X - ex) / ea) ** 2 - ((Y - ey) / eb) ** 2
        return np.where(e > 0, -hz + 0.0012 + 0.0094 * np.sqrt(np.clip(e, 0, 1)) ** 0.35, -hz + 0.0012)

    def bottom(X, Y):
        return np.full_like(X, -hz)

    ob = pouch("bakauke", hx, hy, -hz, top, bottom, seal=0.008, seed=7)
    export_obj(ob, out / "pouch.obj")
    return [part("pouch", "pouch.obj", ["bakauke_0.png"], 0.6, 0.75)]


def make_tirol(tex, out):
    top, side = soft_box("tirol", 0.015, 0.015, 0.0055, bevel=0.0018, dome=0.0006, seed=11)
    export_obj(top, out / "top.obj")
    export_obj(side, out / "side.obj")
    return [part("top", "top.obj", ["tirol_0.png", "tirol_1.png", "tirol_2.png"], 0.5, 0.6),
            {"name": "side", "mesh": "side.obj", "rgba": [0.12, 0.12, 0.13, 1], "specular": 0.5, "shininess": 0.6}]


def make_chocoball(tex, out):
    top, side = soft_box("chocoball", 0.0495, 0.026, 0.011, bevel=0.0012, dome=0.0, seed=13)
    export_obj(top, out / "top.obj")
    export_obj(side, out / "side.obj")
    return [part("top", "top.obj", ["chocoball_0.png"], 0.3, 0.4),
            {"name": "side", "mesh": "side.obj", "rgba": [0.93, 0.76, 0.18, 1], "specular": 0.3, "shininess": 0.4}]


# ---------------------------------------------------------------- 12/25 夕に足したお菓子（event/new_sweets.py の大きさ）

NS = {}


def _ns():
    import importlib.util
    f = Path(__file__).resolve().parents[2] / "src/robosim/event/new_sweets.py"
    sp = importlib.util.spec_from_file_location("new_sweets", f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _lumps(X, Y, base, pts, h, r):
    z = np.full_like(X, base)
    for cx, cy in pts:
        z = np.maximum(z, base + h * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * r * r)))
    return z


def _rand_pts(n, hx, hy, seed, fx=0.75, fy=0.7):
    rng = np.random.default_rng(seed)
    return [(rng.uniform(-fx, fx) * hx, rng.uniform(-fy, fy) * hy) for _ in range(n)]


def _flat_bottom(hz):
    return lambda X, Y: np.full_like(X, -hz)


def _bag(kind, out, top, seal, seed, pinch=0.0, spec=0.6, shin=0.75, nu=120, nv=56):
    k = NS["m"].KINDS[kind]
    hx, hy, hz = k["size"]
    ob = pouch(kind, hx, hy, -hz, top(hx, hy, hz), _flat_bottom(hz), seal=seal, seed=seed, pinch=pinch, nu=nu, nv=nv)
    export_obj(ob, out / "pouch.obj")
    return [part("pouch", "pouch.obj", NS["m"].PHOTOS[kind], spec, shin)]


def make_norip(tex, out):
    # 空気でふくらんだ小袋。中のあられとピーナッツで、上の面が少しでこぼこ
    def top(hx, hy, hz):
        pts = _rand_pts(14, hx, hy, 21)
        return lambda X, Y: np.minimum(_lumps(X, Y, hz * 0.75, pts, hz * 0.3, 0.012), hz)
    return _bag("norip", out, top, seal=0.009, seed=21, spec=0.55, shin=0.7)


def make_kitkat(tex, out):
    # 1 枚ずつの袋の中に、2 本の棒のチョコ（真ん中に長い溝）
    def top(hx, hy, hz):
        def f(X, Y):
            bar = (np.abs(X) < hx - 0.006) & (np.abs(Y) < hy * 0.85)
            groove = 1 - 0.35 * np.exp(-(Y ** 2) / (2 * 0.0012 ** 2))
            return np.where(bar, hz * groove, -hz + 0.002)
        return f
    return _bag("kitkat", out, top, seal=0.005, seed=22, spec=0.65, shin=0.8)


def make_kakimochi(tex, out):
    # 透けた小袋に、いろいろな形のかきもち（大きなでこぼこ）
    def top(hx, hy, hz):
        pts = _rand_pts(18, hx, hy, 23)
        return lambda X, Y: np.minimum(_lumps(X, Y, hz * 0.35, pts, hz * 0.65, 0.009), hz)
    return _bag("kakimochi", out, top, seal=0.008, seed=23, spec=0.65, shin=0.8)


def make_happyturn(tex, out):
    # 両端をねじった包み。真ん中に、楕円の平たいせんべい
    def top(hx, hy, hz):
        a, b = hx * 0.62, hy * 0.85
        def f(X, Y):
            e = 1 - (X / a) ** 2 - (Y / b) ** 2
            return np.where(e > 0, -hz + 0.002 + (2 * hz - 0.002) * np.sqrt(np.clip(e, 0, 1)) ** 0.25, -hz + 0.0015)
        return f
    return _bag("happyturn", out, top, seal=hx_frac(0.36), seed=24, pinch=0.6, spec=0.6, shin=0.75)


def hx_frac(f):
    return NS["m"].KINDS["happyturn"]["size"][0] * f


def make_thunder(tex, out):
    # 1 本ずつの袋の中に、ざくざくした棒のチョコ（上の面に小さなでこぼこ）
    def top(hx, hy, hz):
        pts = _rand_pts(30, hx, hy, 25, 0.8, 0.6)
        def f(X, Y):
            bar = (np.abs(X) < hx - 0.005) & (np.abs(Y) < hy * 0.82)
            return np.where(bar, np.minimum(_lumps(X, Y, hz * 0.8, pts, hz * 0.2, 0.0025), hz), -hz + 0.002)
        return f
    return _bag("thunder", out, top, seal=0.0045, seed=25, spec=0.6, shin=0.8)


def make_jelly(tex, out):
    # フィルムの中に、丸くふくらんだゼリー
    def top(hx, hy, hz):
        a, b = hx * 0.8, hy * 0.85
        def f(X, Y):
            e = 1 - (X / a) ** 2 - (Y / b) ** 2
            return np.where(e > 0, -hz + 0.001 + (2 * hz - 0.001) * np.sqrt(np.clip(e, 0, 1)) ** 0.6, -hz + 0.001)
        return f
    return _bag("jelly", out, top, seal=0.004, seed=26, spec=0.8, shin=0.9, nu=90, nv=70)


def _wrapped_box(kind, out, bevel, dome, seed, spec, shin):
    k = NS["m"].KINDS[kind]
    hx, hy, hz = k["size"]
    top, side = soft_box(kind, hx, hy, hz, bevel=bevel, dome=dome, seed=seed)
    export_obj(top, out / "top.obj")
    export_obj(side, out / "side.obj")
    return [part("top", "top.obj", NS["m"].PHOTOS[kind], spec, shin),
            {"name": "side", "mesh": "side.obj", "rgba": k["side"], "specular": spec, "shininess": shin}]


def make_caramel(tex, out):
    return _wrapped_box("caramel", out, bevel=0.0018, dome=0.0004, seed=27, spec=0.45, shin=0.6)


def make_alphabet(tex, out):
    return _wrapped_box("alphabet", out, bevel=0.0009, dome=0.0002, seed=28, spec=0.7, shin=0.85)


NEW_BUILDERS = {"norip": make_norip, "kitkat": make_kitkat, "caramel": make_caramel, "alphabet": make_alphabet,
                "kakimochi": make_kakimochi, "happyturn": make_happyturn, "thunder": make_thunder, "jelly": make_jelly}


BUILDERS = {"hichew": make_karupasu, "chucan": make_chucan, "bakauke": make_bakauke,
            "tirol": make_tirol, "chocoball": make_chocoball}


def main():
    tex, out_root = _args()
    import shutil
    NS["m"] = _ns()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None  # 例: --only norip,kitkat
    for kind, fn in {**BUILDERS, **NEW_BUILDERS}.items():
        if only and kind not in only:
            continue
        _reset()
        out = out_root / kind
        out.mkdir(parents=True, exist_ok=True)
        parts = fn(tex, out)
        for p in parts:
            for t in p.get("textures", []):
                shutil.copy(tex / t, out / t)
        man = {"parts": parts, "made_from": {"script": "tools/blender/make_real_sweets.py",
                                              "blender": bpy.app.version_string}}
        (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{kind}: {out}")


main()
