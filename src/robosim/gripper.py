"""グリッパの開き: モータの角度 [rad] と、指と指のあいだの幅 [mm] の対応（実機の測った値、12/16）。

直線ではないので、表を補間する。0 rad は 4.2mm（指先がそろいきらない）、ドライバのハードの上限 4.5 rad で約 76mm。
物に当たって止まった位置: 幅 9mm の板で 0.28 rad、20mm の箱で 1.13、22mm で 1.31、52mm で 2.12〜2.39（間の 2.25 を使う）。
numpy だけに頼る（実機側からも import できる）。
"""

from __future__ import annotations

import numpy as np

RAD = np.array([0.0, 0.28, 1.13, 1.31, 2.25, 4.5])
WIDTH_MM = np.array([4.2, 9.0, 20.0, 22.0, 52.0, 76.0])
MAX_RAD = 4.5


def width_mm(rad: float) -> float:
    return float(np.interp(rad, RAD, WIDTH_MM))


def rad_for(width: float) -> float:
    """幅 [mm] にするための角度 [rad]。"""
    return float(np.interp(width, WIDTH_MM, RAD))
