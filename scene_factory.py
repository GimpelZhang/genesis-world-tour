"""
scene_factory.py - 配置驱动的场景自动生成工厂
Stage 2: 支持目标物体、干扰物、光照、相机参数化配置

Usage:
    from scene_factory import build_scene_from_config, SCENE_1, SCENE_2, SCENE_3
    env = build_scene_from_config(SCENE_1)
"""

import os
import numpy as np
import genesis as gs
from genesis.options.vis import DirectionalLight, AmbientLight


# ==================== 场景配置 ====================

SCENE_1 = {
    "name": "eval_scene_1_blue_target",
    "task_instruction": "Pick up the blue block and lift it.",
    "target": {
        "type": "box",
        "pos": (0.57, -0.10, 0.22),   # 偏右 Y=-0.10，在模型收敛点附近
        "size": (0.04, 0.04, 0.04),
        "color": (0.0, 0.0, 1.0),     # 蓝色
    },
    # table, camera, lighting 使用默认值
}

SCENE_2 = {
    "name": "eval_scene_2_with_distractor",
    "task_instruction": "Pick up the red block and lift it.",
    "target": {
        "type": "box",
        "pos": (0.57, -0.08, 0.22),   # Stage 1 成功位置
        "size": (0.04, 0.04, 0.04),
        "color": (1.0, 0.0, 0.0),     # 红色
    },
    "distractors": [
        {
            "type": "box",
            "pos": (0.50, 0.05, 0.23),  # 目标左上方偏移 ~15cm
            "size": (0.06, 0.06, 0.06), # 比目标大
            "color": (0.0, 1.0, 0.0),   # 绿色，视觉上更显眼
        },
    ],
}

SCENE_3 = {
    "name": "eval_scene_3_visual_perturbation",
    "task_instruction": "Pick up the red block and lift it.",
    "target": {
        "type": "box",
        "pos": (0.57, -0.08, 0.22),   # Stage 1 成功位置
        "size": (0.04, 0.04, 0.04),
        "color": (1.0, 0.0, 0.0),     # 红色
    },
    "camera": {
        "sensor_pos": (1.0, -0.25, 0.6),      # Y 轴偏移 -0.15m
        "sensor_lookat": (0.57, -0.08, 0.2),  # 目标点不变
    },
    "lighting": {
        "ambient_light": (0.15, 0.15, 0.15),   # 暗光环境
        "directional_intensity": 0.3,           # 主光源减弱
    },
}


def get_all_scene_configs():
    """返回所有场景配置列表。"""
    return [SCENE_1, SCENE_2, SCENE_3]


# ==================== 场景构建 ====================

def build_scene_from_config(config):
    """
    从配置字典创建 Genesis 仿真场景。

    Args:
        config: 场景配置字典，见 SCENE_CONFIG_SCHEMA

    Returns:
        dict: {
            "scene": gs.Scene,
            "franka": entity,
            "end_effector": entity,
            "target_entity": entity,
            "distractors": list[entity],
            "cam": camera,
            "target_pos": np.ndarray,
            "target_z_init": float,
            "motors_dof": np.ndarray,
            "fingers_dof": np.ndarray,
        }

    CRITICAL API NOTES (genesis-world 1.2.2):
        - Franka 必须用 URDF 加载，不能用 gs.morphs.Franka()
        - surface/color 必须传给 add_entity()，不能传给 morph 构造函数
        - EEF link 是 "panda_link7"，不是 "hand"
    """

    # --- 1. 解析配置 ---
    cam_opt = config.get("camera", {})
    table_opt = config.get("table", {
        "pos": (0.6, 0.0, 0.1),
        "size": (0.6, 0.8, 0.2),
        "fixed": True,
        "color": (0.6, 0.6, 0.6),
    })
    light_opt = config.get("lighting", {})
    tgt = config["target"]

    # --- 2. 构建光照选项 ---
    vis_options = None
    if light_opt:
        lights = []
        dir_intensity = light_opt.get("directional_intensity", 0.8)
        dir_color = light_opt.get("directional_color", (1.0, 1.0, 1.0))
        dir_dir = light_opt.get("directional_dir", (0, 0, -1))
        lights.append(DirectionalLight(dir=dir_dir, color=dir_color, intensity=dir_intensity))

        ambient_rgb = light_opt.get("ambient_light", (0.1, 0.1, 0.1))
        vis_options = gs.options.VisOptions(
            ambient_light=ambient_rgb,
            lights=lights,
        )

    # --- 3. 创建场景 ---
    scene_kwargs = {
        "show_viewer": False,
        "sim_options": gs.options.SimOptions(dt=0.01),
    }
    if vis_options is not None:
        scene_kwargs["vis_options"] = vis_options
    scene = gs.Scene(**scene_kwargs)

    # --- 4. 添加地面 ---
    scene.add_entity(gs.morphs.Plane())

    # --- 5. 添加桌子 ---
    scene.add_entity(
        gs.morphs.Box(
            pos=table_opt["pos"],
            size=table_opt["size"],
            fixed=table_opt.get("fixed", True),
        ),
        surface=gs.surfaces.Plastic(color=table_opt.get("color", (0.6, 0.6, 0.6))),
    )

    # --- 6. 添加 Franka 机器人 ---
    franka_urdf = os.path.join(
        os.path.dirname(gs.__file__),
        "assets", "urdf", "panda_bullet", "panda.urdf",
    )
    franka = scene.add_entity(gs.morphs.URDF(file=franka_urdf, pos=(0.0, 0.0, 0.0)))

    # --- 7. 添加目标物体 ---
    target_entity = scene.add_entity(
        gs.morphs.Box(pos=tgt["pos"], size=tgt["size"]),
        surface=gs.surfaces.Plastic(color=tgt["color"]),
    )

    # --- 8. 添加干扰物 ---
    distractors = []
    for d in config.get("distractors", []):
        if d["type"] == "cylinder":
            dist_entity = scene.add_entity(
                gs.morphs.Cylinder(pos=d["pos"], radius=d["radius"], height=d["height"]),
                surface=gs.surfaces.Plastic(color=d["color"]),
            )
        else:  # box
            dist_entity = scene.add_entity(
                gs.morphs.Box(pos=d["pos"], size=d["size"]),
                surface=gs.surfaces.Plastic(color=d["color"]),
            )
        distractors.append(dist_entity)

    # --- 9. 配置相机传感器 ---
    cam = scene.add_camera(
        res=(224, 224),
        pos=cam_opt.get("sensor_pos", (1.0, -0.1, 0.6)),
        lookat=cam_opt.get("sensor_lookat", (0.57, -0.08, 0.2)),
        up=(0, 0, 1),
    )

    # --- 10. 构建场景 ---
    scene.build()

    # --- 11. 配置关节 PD 增益 ---
    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)

    franka.set_dofs_kp(np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000]), motors_dof)
    franka.set_dofs_kv(np.array([450, 450, 350, 350, 200, 200, 200]), motors_dof)
    franka.set_dofs_kp([100.0, 100.0], fingers_dof)
    franka.set_dofs_kv([10.0, 10.0], fingers_dof)

    # --- 12. 获取 EEF link ---
    end_effector = franka.get_link("panda_link7")

    target_pos = np.array(tgt["pos"], dtype=np.float64)

    return {
        "scene": scene,
        "franka": franka,
        "end_effector": end_effector,
        "target_entity": target_entity,
        "distractors": distractors,
        "cam": cam,
        "target_pos": target_pos,
        "target_z_init": tgt["pos"][2],
        "motors_dof": motors_dof,
        "fingers_dof": fingers_dof,
    }


# ==================== 干扰物位置生成 ====================

def generate_non_overlapping_positions(config, num_positions, max_attempts=100):
    """
    在桌子表面安全区域内生成不重叠的物体位置。

    安全规则：
    1. 位置在桌子安全区域内：X ∈ [0.4, 0.75], Y ∈ [-0.3, 0.3]
    2. 与目标物体的欧氏距离 > 0.15m
    3. 与 Franka 基座 (0,0,0) 的距离 > 0.35m
    4. 任意两个干扰物之间的距离 > 0.12m

    Args:
        config: 场景配置字典
        num_positions: 需要生成的位置数量
        max_attempts: 每个位置的最大重试次数

    Returns:
        list of (x, y, z) 元组

    Raises:
        RuntimeError: 如果无法在 max_attempts 内生成有效位置
    """
    spawn = config.get("spawn_area", {})
    x_range = spawn.get("x_range", (0.4, 0.75))
    y_range = spawn.get("y_range", (-0.3, 0.3))
    target_pos = np.array(config["target"]["pos"][:2])  # 只看 XY
    table_z = config.get("table", {}).get("pos", (0.6, 0.0, 0.1))[2]
    table_half_height = config.get("table", {}).get("size", (0.6, 0.8, 0.2))[2] / 2
    base_z = table_z + table_half_height + 0.02  # 桌面高度 + 物体半高偏移

    positions = []

    for i in range(num_positions):
        for attempt in range(max_attempts):
            x = np.random.uniform(*x_range)
            y = np.random.uniform(*y_range)
            candidate = np.array([x, y])

            # 规则 2: 与目标距离 > 0.15m
            if np.linalg.norm(candidate - target_pos) < 0.15:
                continue

            # 规则 3: 与 Franka 基座距离 > 0.35m
            if np.linalg.norm(candidate) < 0.35:
                continue

            # 规则 4: 与其他干扰物距离 > 0.12m
            too_close = False
            for prev in positions:
                if np.linalg.norm(candidate - np.array(prev[:2])) < 0.12:
                    too_close = True
                    break
            if too_close:
                continue

            positions.append((x, y, base_z))
            break
        else:
            raise RuntimeError(
                f"Could not place distractor {i+1} after {max_attempts} attempts. "
                f"Existing positions: {positions}"
            )

    return positions
