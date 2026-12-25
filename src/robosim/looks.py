"""見た目だけの部品（机の木目、お菓子の包装の絵）。当たり判定や重さには関係しない。

絵はその場で描く（画像ファイルは持たない）。包装は実物の写しではなく、種類が見分けられる程度の簡単な絵。
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONTS = [
    "meiryob.ttc", "YuGothB.ttc", "msgothic.ttc",  # Windows
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",  # Mac
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",  # Linux
]


def _font(size: int):
    for name in _FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return None  # 日本語の字体が無い PC では、字を描かない


def _rgb(c) -> tuple[int, int, int]:
    return tuple(int(255 * v) for v in c[:3])


def _text(draw: ImageDraw.ImageDraw, box, text: str, fill, max_size: int) -> None:
    x0, y0, x1, y1 = box
    for size in range(max_size, 9, -2):
        font = _font(size)
        if font is None:
            return
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        if r - l <= (x1 - x0) and b - t <= (y1 - y0):
            draw.text(((x0 + x1 - (r - l)) / 2 - l, (y0 + y1 - (b - t)) / 2 - t), text, font=font, fill=fill)
            return


def label_image(kind: str, label: str, color, w: int, h: int) -> Image.Image:
    """包装を真上から見た絵。w が長い辺。"""
    base = _rgb(color)
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    if kind == "hichew":
        d.rectangle([0, 0, w * 0.07, h], fill=(235, 235, 230))  # 両端の銀紙
        d.rectangle([w * 0.93, 0, w, h], fill=(235, 235, 230))
        d.rounded_rectangle([w * 0.2, h * 0.14, w * 0.8, h * 0.86], radius=h * 0.3, fill=(252, 250, 244))
        _text(d, (w * 0.24, h * 0.2, w * 0.76, h * 0.8), label, base, int(h * 0.62))
    elif kind == "chocoball":
        d.rectangle([0, 0, w, h * 0.16], fill=(150, 30, 30))
        d.ellipse([w * 0.06, h * 0.3, w * 0.06 + h * 0.5, h * 0.8], fill=(96, 52, 26))
        d.ellipse([w * 0.1, h * 0.36, w * 0.1 + h * 0.14, h * 0.5], fill=(150, 96, 60))
        _text(d, (w * 0.36, h * 0.3, w * 0.96, h * 0.82), label, (150, 30, 30), int(h * 0.36))
    else:
        d.rounded_rectangle([w * 0.1, h * 0.15, w * 0.9, h * 0.85], radius=h * 0.2, fill=(252, 250, 244))
        _text(d, (w * 0.14, h * 0.2, w * 0.86, h * 0.8), label, base, int(h * 0.5))
    return img


def band_image(label: str, color, w: int = 256, h: int = 96) -> Image.Image:
    """ボトルに巻くラベル。"""
    img = Image.new("RGB", (w, h), (250, 250, 246))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, h * 0.14], fill=_rgb(color))
    d.rectangle([0, h * 0.86, w, h], fill=_rgb(color))
    for k in range(2):
        _text(d, (w * (0.04 + 0.5 * k), h * 0.2, w * (0.46 + 0.5 * k), h * 0.8), "ラムネ", (30, 110, 150), int(h * 0.5))
    return img


def wood_image(size: int = 512, seed: int = 3) -> Image.Image:
    """机の天板。明るい木目の板を並べた絵。

    Blender の手順（tools/blender/build.sh table）で作った絵があれば、それを使う（0.5m 四方で1枚、つなぎ目なし）。
    """
    made = Path(__file__).resolve().parent / "assets" / "visual" / "table" / "wood.png"
    if made.exists():
        return Image.open(made).convert("RGB")
    rng = np.random.default_rng(seed)
    y = np.arange(size)[:, None] / size
    x = np.arange(size)[None, :] / size
    planks = 4
    row = np.floor(y * planks)
    shade = rng.uniform(-0.05, 0.05, planks)[row.astype(int) % planks]
    shift = rng.uniform(0, 10, planks)[row.astype(int) % planks]
    wobble = 0.03 * np.sin(2 * np.pi * (x * 1.5 + shift)) + 0.015 * np.sin(2 * np.pi * (x * 4.3 + 2 * shift))
    grain = 0.5 + 0.5 * np.sin(2 * np.pi * ((y * planks % 1.0) + wobble) * 9 + shift)
    fine = rng.normal(0, 0.012, (size, 1)) + rng.normal(0, 0.006, (size, size))
    v = 1.0 + shade + 0.06 * (grain - 0.5) + fine
    seam = ((y * planks) % 1.0 < 0.012).astype(float)
    v = v * (1 - 0.25 * seam)
    base = np.array([0.80, 0.66, 0.47])
    img = np.clip(v[..., None] * base, 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))


def add_material(spec: mujoco.MjSpec, name: str, img: Image.Image, **kw) -> str:
    """絵を貼った材質を足す（同じ名前があれば足さない）。材質の名前を返す。"""
    if any(m.name == name for m in spec.materials):
        return name
    img = img.convert("RGB")
    tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.width, height=img.height, nchannel=3)
    tex.data = img.tobytes()
    mat = spec.add_material(name=name, **kw)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return name
