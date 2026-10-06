# ============================================================
# 文件名: test_control.py
# 功能: 本地测试控制算法
# ============================================================

from src.control.control_algorithm import compute_control, reset_pid


if __name__ == "__main__":

    print("=== 控制算法单元测试 ===\n")


    # 场景1
    reset_pid()  
    throttle, brake, steer = compute_control(
        50,
        60,
        25
    )

    print(
        f"场景1 (50→60, 右转25°): "
        f"油门={throttle:.2f}, "
        f"刹车={brake:.2f}, "
        f"转向={steer:.2f}"
    )


    # 场景2
    reset_pid()  
    throttle, brake, steer = compute_control(
        70,
        50,
        -15
    )

    print(
        f"场景2 (70→50, 左转15°): "
        f"油门={throttle:.2f}, "
        f"刹车={brake:.2f}, "
        f"转向={steer:.2f}"
    )


    # 场景3
    reset_pid()  
    throttle, brake, steer = compute_control(
        30,
        30,
        0
    )

    print(
        f"场景3 (30→30, 直行): "
        f"油门={throttle:.2f}, "
        f"刹车={brake:.2f}, "
        f"转向={steer:.2f}"
    )
        
    print("\n================")
    print("额外测试")
    print("================")


    # 急加速
    reset_pid()  
    throttle, brake, steer = compute_control(
        0,
        60,
        0
    )

    print(
        f"急加速 (0→60): "
        f"油门={throttle:.2f}, "
        f"刹车={brake:.2f}, "
        f"转向={steer:.2f}"
    )


    # 高速减速
    reset_pid()  
    throttle, brake, steer = compute_control(
        100,
        40,
        0
    )

    print(
        f"高速减速 (100→40): "
        f"油门={throttle:.2f}, "
        f"刹车={brake:.2f}, "
        f"转向={steer:.2f}"
    )


    # 小误差
    reset_pid()  
    throttle, brake, steer = compute_control(
        49,
        50,
        0
    )

    print(
        f"小误差 (49→50): "
        f"油门={throttle:.2f}, "
        f"刹车={brake:.2f}, "
        f"转向={steer:.2f}"
    )


    # 急转弯
    reset_pid()  
    throttle, brake, steer = compute_control(
        50,
        50,
        30
    )

    print(
        f"急转弯 (速度不变, 右转30°): "
        f"油门={throttle:.2f}, "
        f"刹车={brake:.2f}, "
        f"转向={steer:.2f}"
    )

    print("\n测试完成！")