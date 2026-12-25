import os as _os
import sys as _sys

# 画面のつながっていない Linux（ssh で入った運営の PC など）でも描画できるようにする。mujoco を読み込む前に決める必要がある
if _sys.platform.startswith("linux") and not _os.environ.get("DISPLAY") and "MUJOCO_GL" not in _os.environ:
    _os.environ["MUJOCO_GL"] = "egl"

from .sim import Sim, RunResult  # noqa: E402
from .tasks import TASKS  # noqa: E402
from . import event  # noqa: E402,F401  (イベント用の課題 collect_real など)

__all__ = ["Sim", "RunResult", "TASKS"]
