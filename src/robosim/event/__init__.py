"""イベント（2026-12-26）用の足し算。robosim を読み込むと、自動でここも読み込まれる。

- hard: collect_real の土台（寄せた置き方、上のカメラのずれ）
- real_desk: 課題 collect_real（実機 arm2 の机: トレイ・ダイソーのミニコンテナ・置き方のゆらぎ・実機と同じカメラと見つけ方）
- real_look: collect_real の見た目を実機に合わせる（作業台、Blender の袋・箱の形、包装の絵、机の模様、光、カメラの色）
- basic: 参加者が使える命令を基本の動きだけにする（pick・place・look_closer は使えない。robot.hand_camera を足す）
"""
from . import real_look  # noqa: F401  (hard → real_desk → real_look の順に読み込まれる)
from . import basic  # noqa: F401  (参加者の命令は基本の動きだけ。pick・place・look_closer は使えない、hand_camera を足す)

# 一覧に出すのは、イベントの課題 collect_real と、早く終わったチームの次の課題 collect_sort・tower だけ（collect・collect_hard は collect_real を組み立てる土台）
from robosim import tasks as _T  # noqa: E402
for _name in list(_T.TASKS):
    if _name not in ("collect_real", "collect_sort", "tower"):
        del _T.TASKS[_name]

from . import no_objects  # noqa: F401,E402  (ためし: scene.objects() は使えない。scene.overhead_camera() を足す)
