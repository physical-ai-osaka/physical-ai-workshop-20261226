"""当日の 2 台の実機（アーム1・アーム2）のちがい。シミュレータを、どちらの実機に合わせて動かすかを選ぶ。

選び方: `uv run robosim arm arm1`（または arm2）。リポジトリの .robosim_arm.json に覚える。
環境変数 ROBOSIM_ARM があれば、そちらを使う（`robosim run --arm arm2` などは、これを決めてから走らせる）。
選んでいないときは arm1 として動かす。

ちがう所（命令は手先の位置で書くので、同じプログラムが両方で動く）:
- 上のカメラの取り付け位置（T_base_cam）。実物の校正に、運営が机の上で測った直し（realrun の x_fix・y_fix）を足した値
- 手のカメラの取り付け位置（T_grip_cam）。実物の校正（hand-eye）
- 指の開き幅の上限。アーム1 は 77mm、アーム2 は約 55mm（実機の命令の上限 3.2 rad。12/25 夜に測り直した）
- 開始の位置（home）の腕の姿勢（関節の角度）。上のカメラの写真の手前に写る腕の形
- 写真の色（カメラごとの掛け算）。机の板や照明が台ごとに違う
- 腕の長さ（link_pos）。アーム2 は DM 型で、上腕が 28mm・前腕が 15mm 長い。関節の位置を公式の DM の URDF
  （description/DM/urdf/ReBot_Arm_DM.urdf）の寸法にする
- 腕の形（dm_shape）。アーム2 の土台と腕は公式の DM の形で描き、当たり判定もその形にする（uv run robosim setup で入る）。
  手先のグリッパは、実機ではアーム1 と同じ物なので、同じ形
"""

from __future__ import annotations

import json
import os
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / ".robosim_arm.json"

ARMS = {
    "arm1": dict(
        label="アーム1（B601-RS）",
        grip_max=0.077,
        # 12/25 夜: 実機 realrun が使う T（d435i.json に、机の面の傾きの直し plane_fix と x_fix・y_fix を入れた後）。
        # テープを貼る間にカメラが動いたので、手のカメラの写真 60 枚と同じ点どうしを合わせて測り直した
        T_base_cam=[[-0.051274, -0.998523, 0.017976, 0.243712], [-0.998508, 0.051595, 0.017887, -0.028042],
                    [-0.018788, -0.017032, -0.999679, 0.818535], [0, 0, 0, 1]],
        # 上のカメラ 1280x720 の中身の値（calib/d435i.json）
        overhead_K=dict(fx=912.37, fy=913.09, cx=639.80, cy=369.04),
        hand_shoot_s=0.3,      # 手のカメラ（12/25 22:20 から実機 arm1 もカメラを開いたまま。撮る前に止まって待つ 1.5 秒は別）
        overhead_shoot_s=0.3,  # 上のカメラ
        # 手のカメラ 640x480 の中身の値（12/25 arm1 の D405 を pyrealsense2 で読んだ値。realrun も 640x480 で撮る）
        hand_K=dict(width=640, height=480, fx=394.29, fy=393.58, cx=319.03, cy=238.64),
        # 12/25 夕: hand-eye の校正に、机の面が z=0 になる傾きの直し（カメラの y 軸まわり 1.69°、realrun の hand_C）を掛けた値
        T_grip_cam=[[-0.01166, -0.480566, 0.876882, -0.109314], [-0.999621, -0.016257, -0.022202, 0.009593],
                    [0.024926, -0.876809, -0.480192, 0.099612], [0, 0, 0, 1]],
        home_q=[0.0, 0.041, 0.0, 0.0, 0.0, 0.0],  # 実機の home（全関節 0、j2 のずれ +0.041）
        # 12/25 夕 look_check: 机の色 上 実機 111,138,95 / シミュ 114,135,104、手 実機 127,130,103 / シミュ 121,123,102
        color_gain={"overhead": [0.974, 1.022, 0.913], "hand": [1.050, 1.057, 1.010]},
        # 12/25 夜: 机に貼った緑のテープの枠（上のカメラの写真 1 枚から、辺ごとに直線を合わせた。テープの真ん中の線の角、
        # 奥左・奥右・手前右・手前左、m）。手前の辺は土台の所で切れている（右 y -0.11、左 y +0.19）。定規では見ていない。arm1 のカメラでもテープの色は arm2 とほぼ同じ
        tape=dict(corners=[(0.5585, 0.496), (0.500, -0.542), (-0.0235, -0.504), (0.006, 0.521)], width=0.053,
                  near_gap=(-0.11, 0.19),
                  # 箱を置く所の十字（箱の透明な底ごしの写真から目で読んだ。5mm ほどの誤差）
                  plus=dict(center=(0.406, -0.014), len_x=0.086, len_y=0.089, width=0.05)),
    ),
    "arm2": dict(
        label="アーム2（B601-DM）",
        grip_max=0.055,  # 12/25 夜: グリッパの 0 を取り直して定規で測った。3.2 rad（goto の上限）で指先の間 55mm（前は 62.6mm）
        # 12/25 夜: 机に貼った緑のテープの枠（上のカメラの写真 1 枚から、辺ごとに直線を合わせた。真ん中の線の角、奥左・奥右・
        # 手前右・手前左、m）。手前の辺は土台の下に隠れて見えない。箱を置く所の目印に、十字のテープ（5cm 幅、前後 11cm・左右 10cm）
        tape=dict(corners=[(0.539, 0.457), (0.524, -0.557), (-0.020, -0.537), (0.050, 0.460)], width=0.05,
                  plus=dict(center=(0.409, -0.024), len_x=0.11, len_y=0.097, width=0.053)),
        # d435i_arm2.json に、12/25 昼の measure_fix の直し（x +0.011、y +0.014）を足した値
        T_base_cam=[[-0.022707, -0.999499, -0.022049, 0.284071], [-0.998095, 0.023929, -0.056863, 0.035703],
                    [0.057362, 0.020716, -0.998138, 0.796159], [0, 0, 0, 1]],
        overhead_K=dict(fx=913.5627, fy=912.1407, cx=638.3574, cy=375.4287),  # 1280x720（実機の color）
        # 12/25 夜: 実機 arm2 は、カメラをその回のあいだ開いたままにした（realrun の _LiveCam）。撮るのは、呼んでから届いた
        # 3 枚目で 0.1〜0.5 秒（その回の最初の 1 枚だけ、開いて落ち着くまで 1.3〜2.8 秒）。前は毎回開いて 2.5〜3.5 秒
        hand_shoot_s=0.3,      # 手のカメラ（撮る前に止まって待つ 1.5 秒は別）
        overhead_shoot_s=0.3,  # 上のカメラ
        T_grip_cam=[[-0.009935, -0.479485, 0.877495, -0.104574], [-0.999889, 0.014504, -0.003396, 0.009277],
                    [-0.011099, -0.877431, -0.479575, 0.098344], [0, 0, 0, 1]],
        home_q=[0.0, 0.035, 0.0, 0.0, 0.0, 0.0],  # 実機の home（全関節 0、j2 のずれ +0.035）。DM の寸法で、実機の手先 (0.2545, 0, 0.1785)
        color_gain={"overhead": [1.04, 1.03, 0.90], "hand": [1.0, 1.0, 1.0]},  # 12/26: 上は、実機の写真（12/25 22:24）の机とテープに合わせた。手は合わせていない
        dm_shape=True,
        # 公式 DM の URDF の関節の位置（RS の URDF の、同じ関節の位置との置き換え。body の名前 → [x, y, z] の中で変える成分）
        # （12/25 夕 rebotarm_ros2 の description/DM/urdf/ReBot_Arm_DM.urdf から全部の成分を写した。関節の回る向きは RS の
        # 向きのまま。DM は全部の関節が逆向きで、その換算は実機側（goto）がしている）
        link_pos={"link1": {0: -8.416e-05, 1: 0.0, 2: 0.08465}, "link2": {0: 0.020084, 1: 0.031625, 2: 0.05555},
                  "link3": {0: -0.264, 1: 0.0, 2: 0.0}, "link4": {0: 0.2426, 1: -0.054, 2: -0.001625},
                  "link5": {0: 0.078308, 1: -0.0375, 2: -0.03}, "link6": {0: 0.028008, 1: 0.0, 2: 0.04},
                  "gripper_end": {2: 0.15539}},
    ),
}
DEFAULT = "arm1"


def normalize(name: str | None) -> str | None:
    """'2'・'arm2'・'アーム2' などを 'arm2' にする。分からなければ None。"""
    if name is None:
        return None
    s = str(name).strip().lower().replace("アーム", "arm").replace(" ", "")
    if s in ("1", "2"):
        s = "arm" + s
    return s if s in ARMS else None


def chosen() -> str | None:
    """選んであるアーム（環境変数 → 覚えたファイル）。選んでいなければ None。"""
    env = normalize(os.environ.get("ROBOSIM_ARM"))
    if env:
        return env
    try:
        return normalize(json.loads(FILE.read_text(encoding="utf-8")).get("arm"))
    except (OSError, ValueError, AttributeError):
        return None


def current() -> str:
    return chosen() or DEFAULT


def get() -> dict:
    return ARMS[current()]


def choose(name: str) -> str:
    """アームを選んで覚える。返すのは 'arm1' か 'arm2'。分からない名前なら ValueError。"""
    n = normalize(name)
    if not n:
        raise ValueError(f"アームの名前が分かりません: {name}（arm1 か arm2）")
    FILE.write_text(json.dumps({"arm": n}), encoding="utf-8")
    os.environ["ROBOSIM_ARM"] = n  # 同じプロセスの中で --arm を付けていても、選び直した方を使う
    return n
