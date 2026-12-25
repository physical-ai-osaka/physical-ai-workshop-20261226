"""アームのモデルを、メーカーの公開リポジトリから取ってきて取り込む。

モデルにはライセンスの記載が無いので、このリポジトリには入れず、再配布しない。
使う人が各自で `uv run robosim setup`（または `bash tools/fetch_arm_model.sh`）を一度実行して、手元に取り込む。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = "https://github.com/Seeed-Projects/reBotArmController_ROS2.git"
COMMIT = "4a2b31b569d7856ea310b90f24f7de82374dbc75"  # 2026-12-16 に動作を確かめた版
SUBDIR = "src/rebotarm_bringup/description"  # RS（アーム1）と DM（アーム2）
DEST = Path(__file__).resolve().parent / "assets" / "rebot_b601_rs"
SHAPE = "3"  # 取り込み方の版（import_rs_model.py を変えたら上げる）。12/26: 腕の形が崩れないようにした（2）、アーム2 の DM の形も入れた（3）
MARK = DEST / "SHAPE"


def is_current() -> bool:
    return (DEST / "ReBot_Arm_RS.urdf").exists() and MARK.exists() and MARK.read_text(encoding="utf-8").strip() == SHAPE


def run(cmd: list[str]) -> None:
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main(force: bool = False) -> None:
    if is_current() and not force:
        print(f"アームのモデルはもう入っています: {DEST}\n入れ直すときは uv run robosim setup --force")
        return
    for tool in ("git", "uv"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} が見つかりません。{tool} を入れてからもう一度実行してください")
    tmp = Path(tempfile.mkdtemp(prefix="rebot_model_"))
    try:
        print(f"1/2 モデルを取ってきます（{SOURCE}）")
        run(["git", "clone", "--filter=blob:none", "--no-checkout", "--quiet", SOURCE, str(tmp)])
        run(["git", "-C", str(tmp), "sparse-checkout", "set", SUBDIR])
        run(["git", "-C", str(tmp), "checkout", "--quiet", COMMIT])
        print("2/2 シミュレータ用に取り込みます（描画が軽くなるよう、形を粗くします。1〜2分かかります）")
        new = tmp / "new_model"  # できあがってから入れ替える（途中で失敗しても、前のモデルが残る）
        run(["uv", "run", "--with", "trimesh", "--with", "fast-simplification", "python",
             str(Path(__file__).resolve().parent / "import_rs_model.py"), str(tmp / SUBDIR), str(new)])
        if DEST.exists():
            shutil.rmtree(DEST)
        shutil.copytree(new, DEST)
        MARK.write_text(SHAPE, encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("できました。uv run robosim check で動くかを確かめられます")
