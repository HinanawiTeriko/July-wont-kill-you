"""
command.py

定义车辆控制模块的数据结构。

包括：
    - Action：车辆高层动作枚举
    - VehicleCommand：决策模块发送给控制模块的指令
    - VehicleControl：控制模块输出给执行层的控制参数
"""

from dataclasses import dataclass
from enum import Enum


class Action(Enum):
    """
    高层车辆动作。

    MOVE:
        正常行驶。
        具体速度和方向由 target_speed 和 steering_angle 决定。

    STOP:
        正常停车。

    EMERGENCY_STOP:
        紧急停车。
    """

    MOVE = "move"
    STOP = "stop"
    EMERGENCY_STOP = "emergency_stop"



@dataclass
class VehicleCommand:
    """
    决策模块发送给车辆控制模块的标准指令。

    必填字段：
        action:
            车辆动作类型。

        target_speed:
            目标速度，单位 m/s。

    可选字段：
        timestamp:
            指令时间戳。

        steering_angle:
            目标转向角，单位 degree。
            范围：-30 ~ 30。

        emergency_stop:
            是否紧急停车。

        priority:
            指令优先级。
            范围：0 ~ 100。
    """

    action: Action

    target_speed: float

    timestamp: float = 0.0

    steering_angle: float = 0.0

    emergency_stop: bool = False

    priority: int = 50



@dataclass
class VehicleControl:
    """
    控制模块输出给执行层的车辆控制参数。

    对应 CARLA VehicleControl。

    属性：

        throttle:
            油门。
            范围：0.0 ~ 1.0。

        brake:
            刹车。
            范围：0.0 ~ 1.0。

        steer:
            方向盘。
            范围：-1.0 ~ 1.0。
    """

    throttle: float

    brake: float

    steer: float