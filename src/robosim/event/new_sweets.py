"""実物のお菓子（12/25〜26）。実物を手のカメラで撮った写真（10 種類は表と裏からのスキャン）を見ながら、Blender で 1 つずつ作った形。

size は大きさの「半分の辺」[m]（x が長い向き。形の外側）、mass は 1 個の重さ [kg]（見当。はかっていない）。
見た目と当たり判定は event/mesh/<種類>/（部品ごとの .obj と、manifest.json の hit = 長さの向きに区切った箱）、
絵は event/assets/textures/<種類>_<部品>.png。"""

KINDS = {
    "norip": dict(label="海苔ピーパック", size=[0.0589, 0.0446, 0.0114], mass=0.022, long=False,
         colors=[[0.2, 0.24, 0.22, 1]], side=[0.2, 0.24, 0.22, 1]),
    "kitkat": dict(label="キットカット", size=[0.0413, 0.02, 0.0069], mass=0.012, long=True,
         colors=[[0.05, 0.3, 0.2, 1]], side=[0.05, 0.3, 0.2, 1]),
    "caramel": dict(label="キャラメル", size=[0.0299, 0.0196, 0.0058], mass=0.005, long=True,
         colors=[[0.9, 0.62, 0.25, 1]], side=[0.9, 0.62, 0.25, 1]),
    "alphabet": dict(label="アルファベットチョコ", size=[0.0345, 0.0159, 0.0082], mass=0.0052, long=True,
         colors=[[0.2, 0.17, 0.17, 1]], side=[0.2, 0.17, 0.17, 1]),
    "happyturn": dict(label="ハッピーターン", size=[0.0579, 0.0165, 0.0075], mass=0.004, long=True,
         colors=[[0.93, 0.72, 0.55, 1]], side=[0.93, 0.72, 0.55, 1]),
    "thunder": dict(label="ブラックサンダー", size=[0.0474, 0.0233, 0.0084], mass=0.013, long=True,
         colors=[[0.12, 0.11, 0.12, 1]], side=[0.12, 0.11, 0.12, 1]),
    "jelly": dict(label="果実ゼリー", size=[0.03, 0.016, 0.007], mass=0.009, long=True,
         colors=[[0.65, 0.66, 0.5, 1]], side=[0.65, 0.66, 0.5, 1]),
    "vc3000": dict(label="のど飴の箱", size=[0.0496, 0.0124, 0.0085], mass=0.03, long=True,
         colors=[[0.95, 0.78, 0.1, 1]], side=[0.95, 0.78, 0.1, 1]),
    "arare": dict(label="細長いあられ", size=[0.0479, 0.0181, 0.0041], mass=0.006, long=True,
         colors=[[0.72, 0.58, 0.38, 1]], side=[0.72, 0.58, 0.38, 1]),
    "okaki": dict(label="赤茶色のおかき", size=[0.0479, 0.018, 0.0041], mass=0.006, long=True,
         colors=[[0.72, 0.42, 0.26, 1]], side=[0.72, 0.42, 0.26, 1]),
    "browntwist": dict(label="コーヒーキャラメル", size=[0.0368, 0.0112, 0.0098], mass=0.006, long=True,
         colors=[[0.55, 0.36, 0.25, 1]], side=[0.55, 0.36, 0.25, 1]),
    "cola": dict(label="コーラシガレット", size=[0.0374, 0.023, 0.0079], mass=0.02, long=True,
         colors=[[0.75, 0.1, 0.1, 1]], side=[0.75, 0.1, 0.1, 1]),
    "asparagus": dict(label="しみチョコアスパラガス", size=[0.0645, 0.0537, 0.0145], mass=0.04, long=False,
         colors=[[0.7, 0.08, 0.1, 1]], side=[0.7, 0.08, 0.1, 1]),
}
