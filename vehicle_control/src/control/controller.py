"""
controller.py

车辆控制器

负责将 VehicleCommand 转换为 VehicleControl
"""

from src.control.control_algorithm import compute_control

from src.control.command import (
    Action,
    VehicleCommand,
    VehicleControl,
)

from src.control import config


class VehicleController:
    """
    车辆控制器

    VehicleCommand:
        决策层输入

    VehicleControl:
        执行层输出
    """


    def __init__(self):
        """
        保存上一帧控制结果。

        用于处理未知指令：
        保持车辆当前控制状态。
        """

        self.last_control = VehicleControl(
            throttle=config.MIN_THROTTLE,
            brake=config.NO_BRAKE,
            steer=config.CENTER_STEER
        )


    def process(
        self,
        command: VehicleCommand
    ) -> VehicleControl:
        """
        VehicleCommand
                ↓
        VehicleControl
        """


        # ==========================
        # 紧急停车最高优先级
        # ==========================

        if command.emergency_stop:

            control = VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )

            self.last_control = control

            return control



        # ==========================
        # 未知动作
        # ==========================

        if command.action not in [
            Action.MOVE,
            Action.STOP,
            Action.EMERGENCY_STOP
        ]:

            print(
                f"[Warning] Unknown action: {command.action}, "
                "keep previous control."
            )

            return self.last_control



        # ==========================
        # 停车
        # ==========================

        if command.action == Action.STOP:

            control = VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )

            self.last_control = control

            return control



        # ==========================
        # 紧急停车动作
        # ==========================

        if command.action == Action.EMERGENCY_STOP:

            control = VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )

            self.last_control = control

            return control



        # ==========================
        # 正常行驶
        # 调用控制算法
        # ==========================

        # 决策层统一使用 m/s
        # 控制算法使用 km/h

        current_speed_kmh = (
            command.current_speed * 3.6
        )

        target_speed_kmh = (
            command.target_speed * 3.6
        )


        throttle, brake, steer = compute_control(
            current_speed_kmh,
            target_speed_kmh,
            command.steering_angle
        )


        control = VehicleControl(
            throttle=throttle,
            brake=brake,
            steer=steer
        )


        self.last_control = control

        return control