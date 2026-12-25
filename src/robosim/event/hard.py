"""試作: シミュレーターを実機に近い厳しさにする（staff repo の src に入れる前の、実行時の足し算）。

1. 課題 collect_hard: collect と同じ決まりで、置き方だけ実機の机（トレイの上）に近づける。
   範囲を狭め、すき間なし、長い辺どうしでくっついた組を 2 つ作る（低レベルの難しさ 3 と同じ作り方）。
2. 上のカメラのずれ（ROBOSIM_OVERHEAD_ERR、既定 collect_hard だけ）: 実機で測った 1〜3cm に合わせて、
   配置ごとに決まった向きへのずれ 1.5cm ＋ 物ごとのばらつき 0.6cm、向きのばらつき 8 度を、scene.objects() の値に足す。
   手のカメラ（robot.hand_camera）で測り直せば、正しい値が分かる。
"""
import os
import sys
from dataclasses import replace

import numpy as np


from robosim import sim as S  # noqa: E402
from robosim import tasks as T  # noqa: E402

base = T.TASKS["collect"]
T.TASKS["collect_hard"] = replace(
    base, name="collect_hard",
    description=base.description.replace("3個ずつ、間をあけてばらばらに置いてある。",
                                         "3個ずつ、トレイの上のように寄せて置いてあり、くっついている物もある。"
                                         "上のカメラは実物と同じくらい正確でない。"),
    extra=dict(base.extra, level=3, area=((0.19, 0.31), (-0.11, 0.11))),
)

_orig = S.Sim.measure_objects


def measure_objects(self):
    out = _orig(self)
    hard = self.task is not None and self.task.name == "collect_hard"
    if not (hard or os.environ.get("ROBOSIM_OVERHEAD_ERR")):
        return out
    rng = np.random.default_rng(1000 + int(getattr(self, "seed", 0) or 0) * 7 + len(getattr(self, "_err_calls", [])))
    self.__dict__.setdefault("_err_calls", []).append(1)
    bias_dir = np.random.default_rng(int(getattr(self, "seed", 0) or 0)).uniform(0, 2 * np.pi)
    bias = 0.015 * np.array([np.cos(bias_dir), np.sin(bias_dir)])
    for o in out:
        d = bias + rng.normal(0, 0.006, 2)
        o["position"][0] = round(float(o["position"][0] + d[0]), 3)
        o["position"][1] = round(float(o["position"][1] + d[1]), 3)
        o["angle"] = int(((o["angle"] + rng.normal(0, 8) + 90) % 180) - 90)
        m = self._measured[o["name"]]
        m["position"] = [o["position"][0], o["position"][1], m["position"][2]]
        m["angle_deg"] = float(o["angle"])
    return out


S.Sim.measure_objects = measure_objects
