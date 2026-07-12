# ============================================================
# 文件名: control_algorithm.py
# 负责人: [队友名字]
# 功能: 纯控制算法，不依赖 CARLA 或任何模拟器
# ============================================================

def compute_control(current_speed_kmh, target_speed_kmh, steering_angle_deg):
    """
    计算控制量（油门、刹车、转向）

    参数:
        current_speed_kmh (float):  当前车速，单位 km/h
        target_speed_kmh (float):   目标车速，单位 km/h
        steering_angle_deg (float): 目标转向角，单位 度（正=右转，负=左转）

    返回:
        (throttle, brake, steer)
        throttle (float): 油门，范围 0.0 ~ 1.0
        brake    (float): 刹车，范围 0.0 ~ 1.0
        steer    (float): 转向，范围 -1.0 ~ 1.0（负=左，正=右）
    """
    # ======================================================
    # 请在这里实现你的控制算法（PID、MPC、神经网络等）
    # ======================================================

    # ----- 以下为示例（简单比例控制，仅供测试） -----
    # 速度误差 (km/h)
    speed_error = target_speed_kmh - current_speed_kmh

    # 油门/刹车逻辑
    if speed_error > 1.0:
        throttle = min(0.5, speed_error / 100.0)   # 比例增益 0.01
        brake = 0.0
    elif speed_error < -1.0:
        throttle = 0.0
        brake = min(0.5, -speed_error / 100.0)
    else:
        throttle = 0.1   # 轻微油门维持速度
        brake = 0.0

    # 转向映射（假设最大转向角 40° 对应 steer=1.0）
    steer = max(-1.0, min(1.0, steering_angle_deg / 40.0))

    return throttle, brake, steer