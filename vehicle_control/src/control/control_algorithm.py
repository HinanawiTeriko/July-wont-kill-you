# ============================================================
# 文件名: control_algorithm.py
# 功能: PID车辆控制算法
# ============================================================


# PID参数
KP = 0.012
KI = 0.0002
KD = 0.006

def reset_pid():
    global previous_error
    global integral

    previous_error = 0.0
    integral = 0.0

def compute_control(
    current_speed_kmh,
    target_speed_kmh,
    steering_angle_deg
):
    """
    PID控制车辆速度。

    输入:
        current_speed_kmh:
            当前速度 km/h

        target_speed_kmh:
            目标速度 km/h

        steering_angle_deg:
            转向角 degree

    输出:
        throttle, brake, steer
    """

    global previous_error
    global integral


    # =====================
    # PID速度控制
    # =====================

    error = (
        target_speed_kmh
        -
        current_speed_kmh
    )


    # 积分项
    # 积分项
    integral = integral * 0.9 + error

    # 接近目标速度
    if abs(error) < 1:
        integral = 0
        previous_error = 0

    # 防止积分爆炸
    integral = max(
        -100,
        min(100, integral)
    )


    # 微分项
    derivative = (
        error
        -
        previous_error
    )


    control = (
        KP * error
        +
        KI * integral
        +
        KD * derivative
    )


    previous_error = error


    # =====================
    # 油门 / 刹车
    # =====================

    if control > 0:

        throttle = min(
            1.0,
            control
        )

        brake = 0.0

    else:

        throttle = 0.0

        brake = min(
            1.0,
            -control
        )


    # =====================
    # 转向
    # =====================

    steer = max(
        -1.0,
        min(
            1.0,
            steering_angle_deg / 40.0
        )
    )

        # =====================
    # 消除浮点误差
    # 防止出现 -0.00
    # =====================

    if abs(throttle) < 0.001:
        throttle = 0.0

    if abs(brake) < 0.001:
        brake = 0.0

    if abs(steer) < 0.001:
        steer = 0.0
    
    return (
        round(throttle,3),
        round(brake,3),
        round(steer,3)
    )