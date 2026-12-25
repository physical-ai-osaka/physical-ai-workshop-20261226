"""カメラの色と深度から、机の上のお菓子の位置・向き・大きさを測る（numpy だけ。mujoco は使わない）。

実機のカメラ（上の D435i、手の D405）の画像にもそのまま使えるように、入力は
  color: (H, W, 3) uint8（今は使っていない。種類を色で見分けるときのために受け取る）
  depth: (H, W) float [m]、色の画像に合わせた深度（0 は測れなかった画素）
  K: (fx, fy, cx, cy) か 3x3 の行列、dist: レンズのゆがみ (k1, k2, p1, p2, k3)（無ければ None）
  T_base_cam: 4x4、アームの座標から見たカメラの位置・姿勢（OpenCV の向き: x 右、y 下、z 前）
  desk_z: アームの座標での机の高さ [m]
とし、位置はアームの座標 [m]、向きは真上から見た長い辺の向き [度]（-90〜90）で返す。

detect: 上のカメラで、机の上の物を全部見つける。
"""

from __future__ import annotations

from collections import deque

import numpy as np

CELL = 0.002  # 点をまとめて塊に分けるときの、真上から見た升目 [m]


def _K(K) -> tuple[float, float, float, float]:
    K = np.asarray(K, dtype=float)
    if K.shape == (3, 3):
        return K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return tuple(float(v) for v in K[:4])


def _undistort(x: np.ndarray, y: np.ndarray, dist) -> tuple[np.ndarray, np.ndarray]:
    """正規化した画像の座標から、ゆがみを取り除く（Brown-Conrady をくり返しで逆に解く）。"""
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    x0, y0 = x.copy(), y.copy()
    for _ in range(5):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (x0 - dx) / radial, (y0 - dy) / radial
    return x, y


def backproject(depth: np.ndarray, K, T_base_cam, dist=None, stride: int = 1) -> np.ndarray:
    """深度の画素を、アームの座標の点 (N, 3) にする。測れなかった画素は除く。"""
    fx, fy, cx, cy = _K(K)
    d = np.asarray(depth, dtype=float)[::stride, ::stride]
    v, u = np.nonzero(d > 0)
    z = d[v, u]
    x = (u * stride - cx) / fx
    y = (v * stride - cy) / fy
    if dist is not None and np.any(np.asarray(dist, dtype=float) != 0):
        x, y = _undistort(x, y, dist)
    pc = np.stack([x * z, y * z, z], axis=1)
    T = np.asarray(T_base_cam, dtype=float)
    return pc @ T[:3, :3].T + T[:3, 3]


def _drop_fixtures(p: np.ndarray, boxes, solid=None) -> np.ndarray:
    """動かない物の点を除く。boxes: 箱の内寸の半分 [(cx, cy, hx, hy), ...]（壁とふち: 内側の縁から外へ 12mm、内へ 3mm）。
    solid: 中まで全部除く四角 [(cx, cy, hx, hy), ...]（アームの台座の下の板など）。"""
    keep = np.ones(len(p), dtype=bool)
    for cx, cy, hx, hy in solid or ():
        keep &= ~((np.abs(p[:, 0] - cx) < hx) & (np.abs(p[:, 1] - cy) < hy))
    for cx, cy, hx, hy in boxes or ():
        ax, ay = np.abs(p[:, 0] - cx), np.abs(p[:, 1] - cy)
        outer = (ax < hx + 0.012) & (ay < hy + 0.012)
        inner = (ax < hx - 0.003) & (ay < hy - 0.003)
        keep &= ~(outer & ~inner)
    return p[keep]


def _clusters(xy: np.ndarray, min_points: int, cell: float | None = None) -> list[np.ndarray]:
    """真上から見て、つながっている点の塊に分ける（cell の升目で 8 近傍。既定は CELL）。塊ごとの点の番号を返す。"""
    if len(xy) == 0:
        return []
    ij = np.floor(xy / (cell or CELL)).astype(np.int64)
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    index = {tuple(k): n for n, k in enumerate(keys)}
    label = -np.ones(len(keys), dtype=np.int64)
    nlab = 0
    for start in range(len(keys)):
        if label[start] >= 0:
            continue
        label[start] = nlab
        queue = deque([start])
        while queue:
            a = queue.popleft()
            i, j = keys[a]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    b = index.get((i + di, j + dj))
                    if b is not None and label[b] < 0:
                        label[b] = nlab
                        queue.append(b)
        nlab += 1
    point_label = label[inv]
    order = np.argsort(point_label, kind="stable")
    bounds = np.searchsorted(point_label[order], np.arange(nlab + 1))
    groups = [order[bounds[k]:bounds[k + 1]] for k in range(nlab)]
    return [g for g in groups if len(g) >= min_points]


def _pca(xy: np.ndarray):
    """中心（長い向き・短い向きの、端と端の真ん中）、長い向きの角度 [度]、長さと幅 [m]。"""
    mean = xy.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((xy - mean).T))
    axis = v[:, np.argmax(w)]
    side = np.array([-axis[1], axis[0]])
    a, b = (xy - mean) @ axis, (xy - mean) @ side
    a_lo, a_hi = np.percentile(a, [1, 99])
    b_lo, b_hi = np.percentile(b, [1, 99])
    center = mean + axis * (a_lo + a_hi) / 2 + side * (b_lo + b_hi) / 2
    angle = (float(np.degrees(np.arctan2(axis[1], axis[0]))) + 90.0) % 180.0 - 90.0
    return center, angle, float(a_hi - a_lo), float(b_hi - b_lo)


def detect(color, depth, K, T_base_cam, desk_z: float = 0.0, kinds: dict | None = None, dist=None,
           boxes=None, solid=None, min_h: float = 0.003, max_h: float = 0.06, stride: int = 1, tolerance: float = 0.3,
           keep_unknown: bool = False) -> list[dict]:
    """上のカメラの 1 枚から、机の上の物を見つける。

    kinds: {種類: (長さ, 幅, 高さ) [mm]}。いちばん近い大きさの種類にする（どの種類とも tolerance 以上違えば除く）。
    kinds が無ければ、種類は None のまま全部返す。boxes・solid: 除く所（_drop_fixtures）。箱の内側は、箱の底を高さの基準にする。
    keep_unknown: どの種類にも合わない塊（重なった物など）も kind None で返す。そのとき "volume_ml"（見えている体積）を付ける。
    返す値: [{"kind", "position": [x, y, z（高さの真ん中）], "angle_deg", "size_mm": [長さ, 幅, 高さ]}]
    """
    p = backproject(depth, K, T_base_cam, dist, stride)
    # 高さの基準: ふつうは机の面。箱の内側は箱の底（底の板の厚みの分だけ高い）を基準にする。
    # 底の高さ: 内側の点のうち、低い方 10% の高さから 5mm 以内の点の中央値（深度のばらつきに強く、物が 9 割を覆っていなければ底が写っている）
    base = np.full(len(p), desk_z)
    for cx, cy, hx, hy in boxes or ():
        inner = (np.abs(p[:, 0] - cx) < hx - 0.003) & (np.abs(p[:, 1] - cy) < hy - 0.003)
        if int(inner.sum()) > 50:
            z = p[inner, 2]
            low = np.percentile(z, 10)
            base[inner] = float(np.clip(np.median(z[z < low + 0.005]), desk_z, desk_z + 0.02))
    h = p[:, 2] - base
    sel = (h > min_h) & (h < max_h)
    p = np.column_stack([p[sel], base[sel]])  # 4 列目に基準の高さ
    p = _drop_fixtures(p, boxes, solid)
    min_points = max(8, 40 // (stride * stride))

    def measure(q):
        center, angle, length, width = _pca(q[:, :2])
        floor = float(np.median(q[:, 3]))
        height = float(np.percentile(q[:, 2] - q[:, 3], 95))
        size = np.array([length, width, height]) * 1000
        best, err = None, np.inf
        for k, ref in (kinds or {}).items():
            e = float(np.max(np.abs(size - np.asarray(ref, dtype=float)) / np.maximum(np.asarray(ref, dtype=float), 8.0)))
            if e < err:
                best, err = k, e
        return dict(kind=best, position=[float(center[0]), float(center[1]), floor + height / 2],
                    angle_deg=angle, size_mm=[round(float(v), 1) for v in size]), err

    def split(q, depth_left):
        """種類に合わない塊は、くっついた物かもしれない: いちばん上の面（4mm 以内）だけを 1mm の升目でつなぎ直し、
        いくつかに分かれたら、残りの点をいちばん近い所へ配って、それぞれ測り直す。"""
        top = q[:, 2] > np.percentile(q[:, 2], 95) - 0.004
        subs = _clusters(q[top, :2], min_points=min_points, cell=0.001)
        if len(subs) < 2 or depth_left == 0:
            return None
        seeds = [q[top][g, :2] for g in subs]
        # 12/20 実機: 机の上の大きな物（はかり等）が 6 万点の塊になり、一度に計算すると 430MB 使って止まった。
        # 2048 点ずつに分けて、いちばん近い種までの距離を出す（結果は同じ）
        def nearest(c):
            out = np.empty(len(q))
            for i in range(0, len(q), 2048):
                out[i:i + 2048] = np.min(np.linalg.norm(q[i:i + 2048, None, :2] - c[None, ::4], axis=2), axis=1)
            return out
        d = np.stack([nearest(c) for c in seeds], axis=1)
        owner = np.argmin(d, axis=1)
        return [q[owner == i] for i in range(len(subs))]

    out = []
    todo = [(p[g], 2) for g in _clusters(p[:, :2], min_points=min_points)]
    while todo:
        q, depth_left = todo.pop()
        found, err = measure(q)
        if kinds and err > tolerance:
            parts = split(q, depth_left)
            if parts:
                todo += [(part, depth_left - 1) for part in parts if len(part) >= min_points]
            elif keep_unknown:
                found["kind"] = None
                found["volume_ml"] = _volume_ml(q)
                out.append(found)
            continue
        if not kinds:
            found["kind"] = None
        out.append(found)
    out.sort(key=lambda o: (o["position"][0], o["position"][1]))
    return out


def _volume_ml(q: np.ndarray) -> float:
    """塊の見えている体積 [mL]: 2mm の升目ごとのいちばん高い所 × 升目の面積の和（下に隠れた所も詰まっているとみなす）。"""
    ij = np.floor(q[:, :2] / CELL).astype(np.int64)
    h = q[:, 2] - q[:, 3]
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    top = np.zeros(len(keys))
    np.maximum.at(top, inv.reshape(-1), h)
    return float(top.sum() * CELL * CELL * 1e6)
