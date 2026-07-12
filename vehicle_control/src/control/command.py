"""
command.py

定义控制模块的数据结构。

包括：
    - Action：车辆动作枚举
    - VehicleCommand：上层控制指令
    - VehicleControl：车辆底层控制参数
"""
from dataclasses import dataclass
from enum import Enum


class Action(Enum):
    """
    高层车辆动作
    """

    FORWARD = "forward"
    LEFT = "left"
    RIGHT = "right"
    STOP = "stop"
    EMERGENCY_STOP = "emergency_stop"


@dataclass
class VehicleCommand:
    """
    上层模块发送给控制模块的标准格式
    """

    action: Action
    target_speed: float = 0.0
@dataclass
class VehicleControl:
    """
    控制模块输出给执行层的车辆控制参数。

    属性：
        throttle：油门（0.0 ~ 1.0）
        brake：刹车（0.0 ~ 1.0）
        steer：方向盘（-1.0 ~ 1.0）
    """

    throttle: float
    brake: float
    steer: float