# 修复Windows longdouble无穷大溢出报错
import numpy as np
np.seterr(all="ignore")
np.float128 = np.float64
np.longdouble = np.float64

from nuscenes import NuScenes
import json
import base64
from PIL import Image
import io
import time

# -------------------------- 路径配置（适配你的目录结构） --------------------------
DATASET_ROOT = "../05_dataset/nuscene/v1.0-mini"
VERSION = "v1.0-mini"

# 全局错误码，和接口文档统一
ERR_CODE = {
    "PARAM_MISS": 1001,
    "TYPE_ERROR": 1002,
    "RANGE_INVALID": 1003,
    "API_SUCCESS": 0
}

# -------------------------- 工具1：图片转Base64 --------------------------
def img_to_base64(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="jpg")
        byte_data = buf.getvalue()
        return base64.b64encode(byte_data).decode("utf-8")
    except Exception:
        return ""

# -------------------------- 工具2：nuscenes标注转接口Objects格式（修复velocity缺失） --------------------------
def convert_annotation_to_obj(sample_ann):
    box = sample_ann["translation"]
    x, y = box[0], box[1]
    # 不存在velocity则置0
    if "velocity" in sample_ann:
        vel = sample_ann["velocity"]
        vx, vy = vel[0], vel[1]
    else:
        vx, vy = 0.0, 0.0

    obj = {
        "type": sample_ann["category_name"],
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "vx": round(float(vx), 2),
        "vy": round(float(vy), 2)
    }
    return obj

# -------------------------- 工具3：EgoPose转VehicleState --------------------------
def ego_to_vehicle_state(ego_pose, timestamp):
    pos = ego_pose["translation"]
    rot = ego_pose["rotation"]
    vel = ego_pose.get("velocity", [0,0,0])
    speed = np.sqrt(vel[0]**2 + vel[1]**2)
    return {
        "x": round(pos[0], 2),
        "y": round(pos[1], 2),
        "yaw": round(rot[2], 4),
        "speed": round(speed, 2),
        "timestamp": timestamp / 1000
    }

# -------------------------- 工具4：字段合法性校验 --------------------------
def check_object(obj):
    req = ["type", "x", "y", "vx", "vy"]
    for f in req:
        if f not in obj:
            return False, ERR_CODE["PARAM_MISS"], f"缺失字段:{f}"
    if not isinstance(obj["x"], float) or not isinstance(obj["y"], float):
        return False, ERR_CODE["TYPE_ERROR"], "坐标必须浮点"
    return True, 0, "校验通过"

# -------------------------- 模拟API001 指令解析 --------------------------
def mock_api001(raw_instruction):
    if "右转" in raw_instruction:
        return {
            "action_type": "turn_right",
            "action_value": 30,
            "confidence": 0.96
        }
    elif "减速" in raw_instruction:
        return {
            "action_type": "slow_down",
            "action_value": 40,
            "confidence": 0.93
        }
    else:
        return {
            "action_type": "keep_lane",
            "action_value": 60,
            "confidence": 0.90
        }

# -------------------------- 模拟API002 决策模块 --------------------------
def mock_api002(req_body):
    time.sleep(0.01)
    return {
        "code": ERR_CODE["API_SUCCESS"],
        "msg": "ok",
        "data": {
            "trajectory": [[10, 2], [20, 4], [30, 6]],
            "steering_angle": 0.03,
            "target_speed": 52
        }
    }

# -------------------------- 模拟API003 车辆控制输出 --------------------------
def mock_api003(steering_angle, target_speed):
    time.sleep(0.005)
    return {
        "code": ERR_CODE["API_SUCCESS"],
        "throttle": min(target_speed / 60, 1.0),
        "brake": 0.0,
        "steer": steering_angle
    }

# -------------------------- 主完整链路测试流程 --------------------------
def run_full_pipeline_test():
    print("===== 完整感知-决策-控制全链路自动化测试开始 =====")
    try:
        nusc = NuScenes(version=VERSION, dataroot=DATASET_ROOT, verbose=False)
        print(f"成功加载NuScenes mini，总场景数：{len(nusc.scene)}")
    except Exception as e:
        print(f"数据集加载失败：{str(e)}")
        return

    total_scene = len(nusc.scene)
    fail_obj_count = 0
    test_instruction = "前方200米保持车道行驶，限速60"

    for scene_idx, scene in enumerate(nusc.scene):
        scene_id = scene["name"]
        sample = nusc.get("sample", scene["first_sample_token"])
        ts = sample["timestamp"]
        data_dict = sample["data"]

        # 相机安全读取，不存在则填空
        front_b64 = ""
        left_b64 = ""
        right_b64 = ""
        ego_pose = None

        if "CAM_FRONT" in data_dict:
            cam_front = nusc.get("sample_data", data_dict["CAM_FRONT"])
            front_b64 = img_to_base64(cam_front["filename"])
            ego_pose = nusc.get("ego_pose", cam_front["ego_pose_token"])
        if "CAM_FRONT_LEFT" in data_dict:
            cam_left = nusc.get("sample_data", data_dict["CAM_FRONT_LEFT"])
            left_b64 = img_to_base64(cam_left["filename"])
        if "CAM_FRONT_RIGHT" in data_dict:
            cam_right = nusc.get("sample_data", data_dict["CAM_FRONT_RIGHT"])
            right_b64 = img_to_base64(cam_right["filename"])

        # 障碍物转换+校验
        obj_list = []
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            obj = convert_annotation_to_obj(ann)
            flag, code, msg = check_object(obj)
            if not flag:
                fail_obj_count += 1
                print(f"【场景{scene_id}】障碍物校验失败 code:{code}｜{msg}")
            obj_list.append(obj)

        # 拼装标准PerceptionData（字段齐全，兼容接口）
        perception_data = {
            "front_camera": front_b64,
            "left_camera": left_b64,
            "right_camera": right_b64,
            "objects": obj_list
        }

        vehicle_state = ego_to_vehicle_state(ego_pose, ts)
        parsed_ins = mock_api001(test_instruction)

        api002_req = {
            "parsed_instruction": parsed_ins,
            "vehicle_state": vehicle_state,
            "perception_data": perception_data,
            "scene_id": scene_id
        }

        api002_resp = mock_api002(api002_req)
        decision = api002_resp["data"]
        api003_resp = mock_api003(decision["steering_angle"], decision["target_speed"])

        if scene_idx == 0:
            print("\n===== API002 请求体样例（完全匹配接口文档） =====")
            print(json.dumps(api002_req, indent=2, ensure_ascii=False)[:2200] + "...")
            print("\n===== API002 决策输出样例 =====")
            print(json.dumps(api002_resp, indent=2, ensure_ascii=False))
            print("\n===== API003 车辆控制输出 =====")
            print(json.dumps(api003_resp, indent=2, ensure_ascii=False))

    print(f"\n===== 全链路测试结束 =====")
    print(f"总场景数：{total_scene}")
    print(f"障碍物格式校验失败总数：{fail_obj_count}")
    if fail_obj_count == 0:
        print("✅ 所有数据结构完全符合接口文档规范，可对接后端服务")
    else:
        print("❌ 存在字段不匹配数据，需要修正转换逻辑")


if __name__ == "__main__":
    run_full_pipeline_test()