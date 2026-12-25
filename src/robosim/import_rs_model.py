"""公式の B601-RS と B601-DM のモデル（Seeed-Projects/reBotArmController_ROS2 の description）を取り込む。

使い方: uv run --with trimesh --with fast-simplification python src/robosim/import_rs_model.py <description のパス> [取り込み先]
（ふだんは uv run robosim setup から呼ばれる）
URDF が参照しているメッシュだけを1つのフォルダに集め、MuJoCo 用の compiler 設定を URDF に足す。
アーム2（DM）は、同じ URDF（RS）の部品の形だけを DM のものに替えて使う。DM の形は meshes/dm_*.stl と dm_parts.json に入れる。
元のメッシュは合計 約130万面あり、内蔵グラフィックスでは描画が遅いので、1つあたり MAX_FACES 面を目安に粗くする（形が崩れる所で止める）。
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(sys.argv[1])
src = root / "RS"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "assets" / "rebot_b601_rs"
(dst / "meshes").mkdir(parents=True, exist_ok=True)

urdf = (src / "urdf" / "ReBot_Arm_RS.urdf").read_text(encoding="utf-8")
used = sorted(set(re.findall(r'filename="package://[^"]*/([^"/]+)"', urdf)))
found = {p.name: p for p in (src / "meshes").rglob("*") if p.is_file()}
MAX_FACES = 3000
AGG = 2  # 粗くする強さ。12/26: 既定の 7 だと、腕の形が数 cm 崩れてとがった岩のようになった。2 なら 1〜4mm（面は少し多く残る）
import fast_simplification
import numpy as np
import trimesh
from trimesh.transformations import euler_matrix, translation_matrix


def bring(path: Path, name: str, move=None) -> None:
    """メッシュを 1 つ、粗くして取り込む（move があれば、その行列で動かしてから）。"""
    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices()
    before = len(mesh.faces)
    if len(mesh.faces) > MAX_FACES:
        v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=MAX_FACES, agg=AGG)
        mesh = trimesh.Trimesh(v, f, process=False)
    if move is not None:
        mesh.apply_transform(move)
    total[0] += before
    total[1] += len(mesh.faces)
    (dst / "meshes" / name).write_bytes(trimesh.exchange.stl.export_stl(mesh))


total = [0, 0]
for name in used:
    bring(found[name], name)


def joint_frame(robot, joint: str):
    o = next(j for j in robot.iter("joint") if j.get("name") == joint).find("origin")
    return translation_matrix([float(v) for v in o.get("xyz").split()]) @ euler_matrix(*[float(v) for v in o.get("rpy").split()], "sxyz")


def import_dm() -> None:
    """DM の形。腕の部品（link1〜6）の座標の向きは RS と同じ。手の部品は、RS の URDF の体の座標に直す。"""
    dm = ET.parse(root / "DM" / "urdf" / "ReBot_Arm_DM.urdf").getroot()
    rs = ET.parse(src / "urdf" / "ReBot_Arm_RS.urdf").getroot()
    dm_hand = joint_frame(dm, "end_joint")  # link6 → DM の手
    rs_hand = joint_frame(rs, "j_gripper_end")
    rs_hand[:3, 3] = dm_hand[:3, 3]  # アーム2 では gripper_end を DM の位置に置く（arms.py の link_pos）
    to_body = {"end_link": ("gripper_end", np.linalg.inv(rs_hand) @ dm_hand)}
    # DM の left の指は、RS の right の側にある
    for link, body, joint in (("finger_left_link", "gripper_right", "gripper_joint2"), ("finger_right_link", "gripper_left", "gripper_joint1")):
        to_body[link] = (body, np.linalg.inv(rs_hand @ joint_frame(rs, joint)) @ dm_hand)
    colors = {m.get("name"): [float(v) for v in m.find("color").get("rgba").split()] for m in dm.findall("material")}
    files = {p.name: p for p in (root / "DM" / "meshes").rglob("*") if p.is_file()}
    parts = []
    for link in dm.iter("link"):
        body, move = to_body.get(link.get("name"), (link.get("name"), None))
        for kind in ("visual", "collision"):
            if kind == "collision" and body in ("gripper_left", "gripper_right"):
                continue  # つかむ指の当たり判定は、確かめてある RS の形のまま（指先の位置は同じ）
            for g in link.findall(kind):
                name = g.find("geometry/mesh").get("filename").split("/")[-1]
                new = f"dm_{'hit_' if kind == 'collision' else ''}{Path(name).stem}.stl"
                bring(files[name], new, move)
                parts.append(dict(body=body, file=new, hit=kind == "collision",
                                  rgba=colors[g.find("material").get("name")] if kind == "visual" else [0.5, 0.5, 0.5, 1]))
    (dst / "dm_parts.json").write_text(json.dumps(parts, indent=1), encoding="utf-8")


import_dm()
print(f"面の数: {total[0]} -> {total[1]}")
compiler = '  <mujoco>\n    <compiler meshdir="meshes" strippath="true" discardvisual="false" balanceinertia="true"/>\n  </mujoco>\n'
urdf = re.sub(r"(<robot[^>]*>\n)", lambda m: m.group(1) + compiler, urdf, count=1)
(dst / "ReBot_Arm_RS.urdf").write_text(urdf, encoding="utf-8")
print(f"{len(used)} 個のメッシュを {dst} に入れました")
