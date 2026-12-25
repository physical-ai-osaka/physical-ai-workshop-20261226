"""実物のお菓子を手のカメラ（D405、色と深さ）で真上近くから撮った写真から、見た目用の形（メッシュ）と包装の絵を作る。

使い方:
  uv run python tools/blender/scan_to_model.py <撮った npz> <種類> [<出す先のフォルダ>]
  npz は staff の撮影プログラム（cap_sweets.py）が保存する物: color, depth, K, T（カメラ → アームの座標）, target（上のカメラで見つけた位置）

やること:
1. 深さを机の上の点にする。target のまわりで、机より 2.5mm 以上高い点のかたまりを、そのお菓子とする
2. 真上から見た長い向き（主成分）をお菓子の x にして、0.5mm ごとの升に、高さ（上の面）と色を集める
3. 上の面を、そのまま（穴は近くの値で埋めて、少しなめらかにして）メッシュにする。下は平ら。ふちは机の高さまで下ろす
4. 包装の絵は、その升の色（真上から見た形）。大きさ（長さ・幅・厚みの半分）を size として出す
出すもの: <出す先>/<種類>/pouch.obj・manifest.json、<絵のフォルダ>/<種類>_scan.png、大きさを print
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CELL = 0.0005


def points(d):
    depth, K, T = d["depth"].astype(float), d["K"], d["T"]
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    pc = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)])
    p = (T @ pc)[:3].T
    return p, d["color"][v, u].astype(float)


def biggest_near(p, target, cell=0.001):
    """target に近い、つながった点のかたまり（1mm の升でつなぐ）。"""
    g = {}
    for i, q in enumerate(p):
        g.setdefault((int(q[0] // cell), int(q[1] // cell)), []).append(i)
    start = min(g, key=lambda c: (c[0] * cell - target[0]) ** 2 + (c[1] * cell - target[1]) ** 2)
    seen, stack, out = {start}, [start], []
    while stack:
        a = stack.pop()
        out.extend(g[a])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                b = (a[0] + dx, a[1] + dy)
                if b in g and b not in seen:
                    seen.add(b)
                    stack.append(b)
    return np.array(out)


def fill(a, ok, n=40):
    """ok でない升を、まわりの ok の升の平均で埋める（n 回まで広げる）。"""
    a, ok = a.copy(), ok.copy()
    for _ in range(n):
        if ok.all():
            break
        s = np.zeros_like(a)
        c = np.zeros(ok.shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                sh = np.roll(np.roll(ok, dy, 0), dx, 1)
                s += np.roll(np.roll(np.where(ok[..., None] if a.ndim == 3 else ok, a, 0), dy, 0), dx, 1)
                c += sh
        new = (~ok) & (c > 0)
        a[new] = (s[new].T / c[new]).T if a.ndim == 3 else s[new] / c[new]
        ok = ok | new
    return a


def blur(a, r=1):
    out = np.zeros_like(a)
    n = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out += np.roll(np.roll(a, dy, 0), dx, 1)
            n += 1
    return out / n


def scan(npz, kind, out_mesh, out_tex):
    d = dict(np.load(npz))
    p, col = points(d)
    target = d["target"]
    near = np.hypot(p[:, 0] - target[0], p[:, 1] - target[1]) < 0.09
    desk = np.median(p[near & (np.hypot(p[:, 0] - target[0], p[:, 1] - target[1]) > 0.07), 2]) if np.any(near) else 0.0
    h = p[:, 2] - desk
    sel = near & (h > 0.0025) & (h < 0.06)
    idx = np.nonzero(sel)[0]
    grp = idx[biggest_near(p[idx], target)]
    q, c, hh = p[grp, :2], col[grp], h[grp]
    m = q.mean(0)
    w, V = np.linalg.eigh(np.cov((q - m).T))
    ax = V[:, np.argmax(w)]
    yaw = float(np.arctan2(ax[1], ax[0]))
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    o = (q - m) @ R.T  # お菓子の座標（x が長い向き）
    lo, hi = np.percentile(o, 0.5, 0), np.percentile(o, 99.5, 0)
    ctr = (lo + hi) / 2
    o -= ctr
    hx, hy = (hi - lo) / 2
    global CELL
    CELL = max(0.0005, 2 * hx / 110)  # 長い向きに約 110 升（大きな袋でも 2 万面くらい）
    nx, ny = int(np.ceil(2 * hx / CELL)) + 3, int(np.ceil(2 * hy / CELL)) + 3
    ix = np.clip(((o[:, 0] + hx) / CELL).astype(int) + 1, 0, nx - 1)
    iy = np.clip(((o[:, 1] + hy) / CELL).astype(int) + 1, 0, ny - 1)
    H = np.zeros((ny, nx))
    C = np.zeros((ny, nx, 3))
    N = np.zeros((ny, nx))
    np.maximum.at(H, (iy, ix), hh)
    np.add.at(C, (iy, ix), c)
    np.add.at(N, (iy, ix), 1)
    ok = N > 0
    C[ok] /= N[ok][:, None]
    # 形の外: 升の点が少しでもある所とその間（穴）を形の中にする
    inside = ok.copy()
    for _ in range(3):
        inside = inside | (np.roll(inside, 1, 0) & np.roll(inside, -1, 0)) | (np.roll(inside, 1, 1) & np.roll(inside, -1, 1))
    H = blur(fill(H, ok), 2)
    C = fill(C, ok)
    H[~inside] = 0.0
    top = float(np.percentile(hh, 97))
    hz = top / 2
    # メッシュ: 升の点（形の中と、そのすぐ外）。外の点は机の高さ。中心を原点、下の面 z = -hz
    keep = inside | np.roll(inside, 1, 0) | np.roll(inside, -1, 0) | np.roll(inside, 1, 1) | np.roll(inside, -1, 1)
    vid = -np.ones((ny, nx), int)
    verts, uvs = [], []
    for j in range(ny):
        for i in range(nx):
            if keep[j, i]:
                vid[j, i] = len(verts)
                x, y = (i - 1) * CELL - hx, (j - 1) * CELL - hy
                z = (H[j, i] if inside[j, i] else 0.0003) - hz
                verts.append((x, y, z))
                uvs.append((i / (nx - 1), j / (ny - 1)))
    nv = len(verts)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, cc, dd = vid[j, i], vid[j, i + 1], vid[j + 1, i + 1], vid[j + 1, i]
            if min(a, b, cc, dd) >= 0:
                faces.append((a, b, cc))
                faces.append((a, cc, dd))
                faces.append((a + nv, cc + nv, b + nv))  # 下の面（平ら、外向き = 下）
                faces.append((a + nv, dd + nv, cc + nv))
    out = Path(out_mesh) / kind
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pouch.obj", "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
        for x, y, z in verts:
            f.write(f"v {x:.5f} {y:.5f} {-hz:.5f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.4f} {v:.4f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.4f} {v:.4f}\n")
        for a, b, cc in faces:
            f.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {cc + 1}/{cc + 1}\n")
    img = Image.fromarray(np.clip(C[::-1], 0, 255).astype(np.uint8))  # 画像の上 = +y
    img = img.resize((512, max(64, int(512 * hy / hx))), Image.LANCZOS)
    tex = f"{kind}_scan.png"
    img.save(Path(out_tex) / tex)
    man = {"parts": [{"name": "pouch", "mesh": "pouch.obj", "textures": [tex], "specular": 0.5, "shininess": 0.6}],
           "made_from": {"script": "tools/blender/scan_to_model.py", "scan": Path(npz).name}}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    size = [round(float(hx), 4), round(float(hy), 4), round(hz, 4)]
    print(f"{kind}: 大きさ（半分）{size}、向き {np.degrees(yaw):.0f} 度、点 {len(grp)}、頂点 {nv * 2}、面 {len(faces)}")
    return size


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "src/robosim/event"
    scan(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else root / "mesh", root / "assets" / "textures")
