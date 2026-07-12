"""
controller.py

车辆控制器
负责将 VehicleCommand 转换为车辆控制参数
"""

from src.control.command import (
    Action,
    VehicleCommand,
    VehicleControl,
)

from src.control import config


class VehicleController:
    """
    车辆控制器

    功能：
        将高层控制指令（VehicleCommand）
        转换为车辆底层控制参数（VehicleControl）。
    """

    def _calculate_throttle(self, target_speed: float) -> float:
        """
        根据目标速度计算油门大小

        参数：
            target_speed (float): 目标速度（km/h）

        返回：
            float：油门大小（0.0 ~ 1.0）
        """

        throttle = target_speed / config.MAX_SPEED

        # 限制油门范围（0.0 ~ 1.0）
        throttle = max(
            config.MIN_THROTTLE,
            min(config.MAX_THROTTLE, throttle)
        )  
        # 保留两位小数
        return round(throttle, 2)

    def process(self, command: VehicleCommand) -> VehicleControl:
        """
        根据 VehicleCommand 生成车辆控制参数。

        参数：
            command (VehicleCommand):
                上层控制命令。

        返回：
            VehicleControl：
                底层车辆控制参数。
        """
        # 计算油门
        throttle = self._calculate_throttle(command.target_speed)

        # ==========================
        # 前进
        # ==========================
        if command.action == Action.FORWARD:

            return VehicleControl(
                throttle=throttle,
                brake=config.NO_BRAKE,
                steer=config.CENTER_STEER
            )

        # ==========================
        # 左转
        # ==========================
        elif command.action == Action.LEFT:

            return VehicleControl(
                throttle=throttle,
                brake=config.NO_BRAKE,
                steer=config.LEFT_STEER
            )

        # ==========================
        # 右转
        # ==========================
        elif command.action == Action.RIGHT:

            return VehicleControl(
                throttle=throttle,
                brake=config.NO_BRAKE,
                steer=config.RIGHT_STEER
            )

        # ==========================
        # 停车
        # ==========================
        elif command.action == Action.STOP:

            return VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )

        # ==========================
        # 紧急停车
        # ==========================
        elif command.action == Action.EMERGENCY_STOP:

            return VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )

        # ==========================
        # 未知动作
        # ==========================
        else:

            print(f"[Warning] 未知动作：{command.action}")

            return VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )