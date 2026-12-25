"""12/25 夕に足したお菓子の、包装の絵（上の面）を描く。実物の写真が撮れたら、同じ名前の写真に置きかえる。

使い方: uv run python tools/blender/make_wraps.py src/robosim/event/assets/textures
絵の縦横の比は、当たり判定の大きさ（event/real_look.py の KINDS）と同じ。色は商品の写真の見当。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_B = "C:/Windows/Fonts/meiryob.ttc"
FONT_R = "C:/Windows/Fonts/meiryo.ttc"
W = 512


def font(px, bold=True):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT_R, px)
    except OSError:
        return ImageFont.load_default()


def canvas(hx, hy, rgb):
    return Image.new("RGB", (W, max(64, int(W * hy / hx))), tuple(int(c * 255) for c in rgb))


def text(d, xy, s, px, fill, bold=True, anchor="mm", stroke=0, stroke_fill=None):
    d.text(xy, s, font=font(px, bold), fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=stroke_fill)


def grain(img, amount=6, seed=0):
    """印刷とフィルムのむら（真っ平らな色だとカメラの絵が作り物に見える）。"""
    a = np.asarray(img, dtype=float)
    rng = np.random.default_rng(seed)
    n = rng.normal(0, amount, a.shape[:2])[..., None]
    return Image.fromarray(np.clip(a + n, 0, 255).astype(np.uint8))


def shine(img, strength=40, seed=0):
    """フィルムの光り（斜めの白い帯）。"""
    w, h = img.size
    over = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(over)
    x0 = int(w * (0.25 + 0.3 * (seed % 3) / 3))
    d.polygon([(x0, 0), (x0 + w // 7, 0), (x0 + w // 7 - h // 2, h), (x0 - h // 2, h)], fill=strength)
    over = over.filter(ImageFilter.GaussianBlur(w / 40))
    white = Image.new("RGB", (w, h), (255, 255, 255))
    return Image.composite(white, img, over)


def seal_ends(img, frac, rgb):
    """両端の、平たく閉じたシールの所（ギザギザ）。"""
    w, h = img.size
    d = ImageDraw.Draw(img)
    s = int(w * frac)
    for x0 in (0, w - s):
        d.rectangle([x0, 0, x0 + s, h], fill=tuple(int(c * 255) for c in rgb))
        for x in range(x0, x0 + s, 6):
            d.line([(x, 0), (x, h)], fill=tuple(int(c * 200) for c in rgb), width=2)
    return img


# ---------------------------------------------------------------- 1つずつ


def norip(hx, hy):
    """亀田の海苔ピーパック（小袋）。緑の袋に、のりを巻いたあられとピーナッツの絵。"""
    img = canvas(hx, hy, (0.10, 0.33, 0.20))
    w, h = img.size
    d = ImageDraw.Draw(img)
    d.rectangle([0, int(h * 0.70), w, h], fill=(214, 170, 40))
    rng = np.random.default_rng(1)
    for _ in range(9):  # あられ（のり付き）
        cx, cy = rng.uniform(0.52, 0.92) * w, rng.uniform(0.18, 0.62) * h
        a = rng.uniform(0, math.pi)
        pts = [(cx + 34 * math.cos(a + t) - 10 * math.sin(a + t) * (k % 2), cy + 14 * math.sin(a + t)) for k, t in enumerate(np.linspace(0, 2 * math.pi, 9))]
        d.polygon(pts, fill=(205, 150, 80))
        d.rectangle([cx - 8, cy - 15, cx + 8, cy + 15], fill=(25, 35, 25))
    for _ in range(8):  # ピーナッツ
        cx, cy = rng.uniform(0.55, 0.95) * w, rng.uniform(0.15, 0.65) * h
        d.ellipse([cx - 13, cy - 9, cx + 13, cy + 9], fill=(232, 196, 140))
    text(d, (int(w * 0.27), int(h * 0.30)), "海苔ピー", 64, (255, 240, 120), stroke=3, stroke_fill=(20, 60, 30))
    text(d, (int(w * 0.27), int(h * 0.52)), "パック", 50, (255, 255, 255))
    text(d, (int(w * 0.50), int(h * 0.85)), "亀田製菓", 34, (30, 60, 30))
    return shine(grain(img, 5, 1), 50, 1)


def kitkat(hx, hy):
    """キットカット ミニ 濃いキャラメル（1枚ずつの袋）。赤い袋、キャラメル色の帯。"""
    img = canvas(hx, hy, (0.80, 0.08, 0.12))
    w, h = img.size
    d = ImageDraw.Draw(img)
    d.rectangle([int(w * 0.60), 0, w, h], fill=(176, 104, 40))
    d.ellipse([int(w * 0.10), int(h * 0.12), int(w * 0.56), int(h * 0.88)], fill=(250, 250, 250))
    text(d, (int(w * 0.33), int(h * 0.50)), "KitKat", 62, (200, 16, 30))
    text(d, (int(w * 0.80), int(h * 0.36)), "濃い", 34, (255, 240, 220))
    text(d, (int(w * 0.80), int(h * 0.68)), "キャラメル", 30, (255, 240, 220))
    img = seal_ends(img, 0.06, (0.72, 0.07, 0.10))
    return shine(grain(img, 4, 2), 55, 2)


def caramel(hx, hy, coffee):
    """ミルク＆コーヒーキャラメル（デイリーワン、1粒ずつの包み）。ミルクはクリーム色、コーヒーは茶色。"""
    bg = (0.42, 0.25, 0.13) if coffee else (0.96, 0.92, 0.78)
    img = canvas(hx, hy, bg)
    w, h = img.size
    d = ImageDraw.Draw(img)
    fg = (250, 230, 200) if coffee else (30, 70, 150)
    d.rectangle([int(w * 0.08), int(h * 0.12), int(w * 0.92), int(h * 0.88)], outline=fg, width=6)
    text(d, (w // 2, int(h * 0.38)), "コーヒー" if coffee else "ミルク", 78 if coffee else 92, fg)
    text(d, (w // 2, int(h * 0.70)), "キャラメル", 70, fg)
    return shine(grain(img, 4, 3 + coffee), 45, 0)


def alphabet(hx, hy, i):
    """名糖 アルファベットチョコレート（1粒ずつの包み）。色のちがう包みに、大きなアルファベット。"""
    cols = [(0.78, 0.10, 0.12), (0.10, 0.30, 0.70), (0.10, 0.55, 0.25), (0.90, 0.70, 0.10)]
    img = canvas(hx, hy, cols[i % 4])
    w, h = img.size
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, w - 10, h - 10], outline=(250, 245, 230), width=8)
    text(d, (w // 2, int(h * 0.46)), "ABCD"[i % 4], int(h * 0.62), (255, 250, 235))
    text(d, (w // 2, int(h * 0.86)), "meito", 40, (255, 250, 235), bold=False)
    return shine(grain(img, 5, 10 + i), 60, i)


def kakimochi(hx, hy):
    """大和 天狗あられ かきもちミックス（小袋）。透けた袋から、いろいろな色のかきもちが見える。下に白い帯の表示。"""
    img = canvas(hx, hy, (0.86, 0.80, 0.70))
    w, h = img.size
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(4)
    cols = [(196, 120, 50), (150, 80, 35), (226, 180, 110), (120, 70, 40), (232, 210, 160), (90, 110, 60)]
    for _ in range(26):
        cx, cy = rng.uniform(0.05, 0.95) * w, rng.uniform(0.05, 0.72) * h
        rx, ry = rng.uniform(18, 36), rng.uniform(10, 22)
        a = rng.uniform(0, math.pi)
        pts = [(cx + rx * math.cos(t) * math.cos(a) - ry * math.sin(t) * math.sin(a),
                cy + rx * math.cos(t) * math.sin(a) + ry * math.sin(t) * math.cos(a)) for t in np.linspace(0, 2 * math.pi, 14)]
        d.polygon(pts, fill=cols[rng.integers(len(cols))])
    d.rectangle([0, int(h * 0.74), w, h], fill=(250, 248, 240))
    d.rectangle([0, int(h * 0.74), int(w * 0.30), h], fill=(190, 30, 30))
    text(d, (int(w * 0.15), int(h * 0.87)), "天狗", 40, (255, 255, 255))
    text(d, (int(w * 0.65), int(h * 0.87)), "かきもちミックス", 44, (120, 30, 20))
    return shine(grain(img, 5, 4), 45, 2)


def happyturn(hx, hy):
    """亀田 ハッピーターン（1枚ずつ、両端をねじった包み）。白っぽい包みに、オレンジの字と模様。"""
    img = canvas(hx, hy, (0.98, 0.93, 0.78))
    w, h = img.size
    d = ImageDraw.Draw(img)
    for x in range(-h, w, 46):  # 斜めのしま
        d.line([(x, h), (x + h, 0)], fill=(250, 200, 120), width=10)
    d.rounded_rectangle([int(w * 0.18), int(h * 0.15), int(w * 0.82), int(h * 0.85)], radius=24, fill=(240, 120, 30))
    text(d, (w // 2, h // 2), "ハッピーターン", 52, (255, 255, 240), stroke=2, stroke_fill=(170, 60, 10))
    return shine(grain(img, 4, 5), 50, 1)


def thunder(hx, hy):
    """ブラックサンダー ミニバー（1本ずつの袋）。黒い袋に黄色い字と赤い稲妻。"""
    img = canvas(hx, hy, (0.07, 0.06, 0.06))
    w, h = img.size
    d = ImageDraw.Draw(img)
    d.polygon([(w * 0.70, h * 0.05), (w * 0.60, h * 0.50), (w * 0.70, h * 0.50), (w * 0.62, h * 0.95),
               (w * 0.82, h * 0.40), (w * 0.72, h * 0.40), (w * 0.80, h * 0.05)], fill=(210, 30, 30))
    text(d, (int(w * 0.36), int(h * 0.36)), "ブラック", 56, (250, 210, 30))
    text(d, (int(w * 0.36), int(h * 0.66)), "サンダー", 56, (250, 210, 30))
    text(d, (int(w * 0.88), int(h * 0.80)), "mini", 30, (250, 250, 250), bold=False)
    img = seal_ends(img, 0.07, (0.10, 0.09, 0.09))
    return shine(grain(img, 5, 6), 60, 0)


def jelly(hx, hy, i):
    """ノーベル やわらか果実ゼリー（1粒ずつのフィルム）。透けたフィルムの中に、果物の色のゼリー。"""
    fruit = [((120, 40, 110), "ぶどう"), ((240, 160, 170), "白桃"), ((245, 140, 30), "みかん"), ((140, 190, 60), "青りんご")][i % 4]
    img = canvas(hx, hy, (0.93, 0.93, 0.92))
    w, h = img.size
    d = ImageDraw.Draw(img)
    d.ellipse([int(w * 0.12), int(h * 0.10), int(w * 0.88), int(h * 0.90)], fill=fruit[0])
    d.ellipse([int(w * 0.25), int(h * 0.20), int(w * 0.45), int(h * 0.40)], fill=tuple(min(255, c + 70) for c in fruit[0]))
    text(d, (w // 2, int(h * 0.58)), fruit[1], 64, (255, 255, 255), stroke=2, stroke_fill=tuple(c // 2 for c in fruit[0]))
    text(d, (w // 2, int(h * 0.94)), "NOBEL", 30, (90, 90, 90), bold=False)
    return shine(grain(img, 4, 20 + i), 70, i)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    import importlib.util
    f = Path(__file__).resolve().parents[2] / "src/robosim/event/new_sweets.py"
    spec = importlib.util.spec_from_file_location("new_sweets", f)
    N = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(N)
    S = {k: v["size"] for k, v in N.KINDS.items()}
    jobs = {
        "norip_0.png": norip(*S["norip"][:2]),
        "kitkat_0.png": kitkat(*S["kitkat"][:2]),
        "caramel_0.png": caramel(*S["caramel"][:2], False),
        "caramel_1.png": caramel(*S["caramel"][:2], True),
        "kakimochi_0.png": kakimochi(*S["kakimochi"][:2]),
        "happyturn_0.png": happyturn(*S["happyturn"][:2]),
        "thunder_0.png": thunder(*S["thunder"][:2]),
    }
    for i in range(4):
        jobs[f"alphabet_{i}.png"] = alphabet(*S["alphabet"][:2], i)
        jobs[f"jelly_{i}.png"] = jelly(*S["jelly"][:2], i)
    for name, img in jobs.items():
        img.save(out / name)
        print(name, img.size)


if __name__ == "__main__":
    main()
