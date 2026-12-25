"""公式の B601-RS のモデル（Seeed-Projects/reBotArmController_ROS2 の description/RS）を取り込む。

使い方: uv run --with trimesh --with fast-simplification python src/robosim/import_rs_model.py <description/RS のパス> [取り込み先]
（ふだんは uv run robosim setup から呼ばれる）
URDF が参照しているメッシュだけを1つのフォルダに集め、MuJoCo 用の compiler 設定を URDF に足す。
元のメッシュは合計 約130万面あり、内蔵グラフィックスでは描画が遅いので、1つあたり MAX_FACES 面まで粗くする。
"""
import re
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "assets" / "rebot_b601_rs"
(dst / "meshes").mkdir(parents=True, exist_ok=True)

urdf = (src / "urdf" / "ReBot_Arm_RS.urdf").read_text(encoding="utf-8")
used = sorted(set(re.findall(r'filename="package://[^"]*/([^"/]+)"', urdf)))
found = {p.name: p for p in (src / "meshes").rglob("*") if p.is_file()}
MAX_FACES = 3000
import fast_simplification
import trimesh

total_before = total_after = 0
for name in used:
    mesh = trimesh.load(found[name], force="mesh")
    mesh.merge_vertices()
    total_before += len(mesh.faces)
    if len(mesh.faces) > MAX_FACES:
        v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=MAX_FACES)
        mesh = trimesh.Trimesh(v, f, process=False)
    total_after += len(mesh.faces)
    (dst / "meshes" / name).write_bytes(trimesh.exchange.stl.export_stl(mesh))
print(f"面の数: {total_before} -> {total_after}")
compiler = '  <mujoco>\n    <compiler meshdir="meshes" strippath="true" discardvisual="false" balanceinertia="true"/>\n  </mujoco>\n'
urdf = re.sub(r"(<robot[^>]*>\n)", lambda m: m.group(1) + compiler, urdf, count=1)
(dst / "ReBot_Arm_RS.urdf").write_text(urdf, encoding="utf-8")
print(f"{len(used)} 個のメッシュを {dst} に入れました")
