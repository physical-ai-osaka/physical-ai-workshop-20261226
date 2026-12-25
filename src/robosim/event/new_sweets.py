"""12/25 夕に足したお菓子（8 種類）。大きさ・重さは、1 個ずつの包みの見当（ネットの内容量 ÷ 個数と、
商品写真の縦横の比から）。実物が机に置けたら、上のカメラ・手のカメラで測って直す。

size は当たり判定の箱の「半分の辺」[m]（x が長い向き）、mass は 1 個の重さ [kg]。
見た目は Blender の形（tools/blender/make_real_sweets.py → event/mesh/<種類>/）と、包装の絵
（tools/blender/make_wraps.py → event/assets/textures/<種類>_<番号>.png）。
このファイルは import なしで読める（make_wraps.py がファイルとして読む）。
"""

KINDS = {
    # 亀田製菓 海苔ピーパック（85g に小袋 3〜4 つ → 1 袋 約 22g）。ふくらんだ小袋 約 12×9cm、厚み 約 2.5cm
    "norip": dict(label="海苔ピーパック", size=[0.060, 0.045, 0.0125], mass=0.022, long=True,
                  colors=[[0.10, 0.33, 0.20, 1]], side=[0.12, 0.36, 0.22, 1]),
    # ネスレ キットカット ミニ 濃いキャラメル（1 枚ずつの袋。2 本の棒のチョコ、約 11.6g）。袋 約 8.6×3.8×1.2cm
    "kitkat": dict(label="キットカット", size=[0.043, 0.019, 0.006], mass=0.012, long=True,
                   colors=[[0.80, 0.08, 0.12, 1]], side=[0.78, 0.10, 0.13, 1]),
    # デイリーワン ミルク＆コーヒーキャラメル（1 粒ずつの包み、約 5g）。約 3.0×2.2×1.0cm。ミルクとコーヒーの 2 色
    "caramel": dict(label="キャラメル", size=[0.015, 0.011, 0.005], mass=0.005, long=False,
                    colors=[[0.96, 0.92, 0.78, 1], [0.42, 0.25, 0.13, 1]], side=[0.90, 0.85, 0.70, 1]),
    # 名糖 アルファベットチョコレート（1 粒 約 5.2g、四角い板を包んだもの）。約 2.8×2.2×0.8cm
    "alphabet": dict(label="アルファベットチョコ", size=[0.014, 0.011, 0.004], mass=0.0052, long=False,
                     colors=[[0.78, 0.10, 0.12, 1], [0.10, 0.30, 0.70, 1], [0.10, 0.55, 0.25, 1], [0.90, 0.70, 0.10, 1]],
                     side=[0.80, 0.80, 0.80, 1]),
    # 大和 天狗あられ かきもちミックス（小袋、約 12g）。透けた袋に、いろいろな形のかきもち。約 10×7×2.4cm
    "kakimochi": dict(label="かきもちミックス", size=[0.050, 0.035, 0.012], mass=0.012, long=True,
                      colors=[[0.86, 0.80, 0.70, 1]], side=[0.84, 0.76, 0.62, 1]),
    # 亀田製菓 ハッピーターン（1 枚ずつ、両端をねじった包み。1 個 約 4g）。ねじりを入れて 約 8×3.4×1.3cm
    "happyturn": dict(label="ハッピーターン", size=[0.040, 0.017, 0.0065], mass=0.004, long=True,
                      colors=[[0.98, 0.93, 0.78, 1]], side=[0.97, 0.88, 0.70, 1]),
    # 有楽製菓 ブラックサンダー ミニバー（1 本ずつの袋、約 13g）。袋 約 6.0×3.2×1.8cm
    "thunder": dict(label="ブラックサンダー", size=[0.030, 0.016, 0.009], mass=0.013, long=True,
                    colors=[[0.07, 0.06, 0.06, 1]], side=[0.08, 0.07, 0.07, 1]),
    # ノーベル やわらか果実ゼリー（1 粒ずつのフィルム、約 9g）。約 4.0×3.0×1.8cm。ぶどう・白桃・みかん・青りんご
    "jelly": dict(label="果実ゼリー", size=[0.020, 0.015, 0.009], mass=0.009, long=False,
                  colors=[[0.47, 0.16, 0.43, 1], [0.94, 0.63, 0.67, 1], [0.96, 0.55, 0.12, 1], [0.55, 0.75, 0.24, 1]],
                  side=[0.90, 0.88, 0.86, 1]),
}

# 包装の絵（event/assets/textures/）
PHOTOS = {"norip": ["norip_0.png"], "kitkat": ["kitkat_0.png"], "caramel": ["caramel_0.png", "caramel_1.png"],
          "alphabet": [f"alphabet_{i}.png" for i in range(4)], "kakimochi": ["kakimochi_0.png"],
          "happyturn": ["happyturn_0.png"], "thunder": ["thunder_0.png"], "jelly": [f"jelly_{i}.png" for i in range(4)]}
