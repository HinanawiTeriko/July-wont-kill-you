"""
controller.py

车辆控制器

负责将 VehicleCommand 转换为 VehicleControl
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


    def _calculate_throttle(
        self,
        target_speed: float
    ) -> float:
        """
        线性速度映射：

            throttle = target_speed / MAX_SPEED

        输出：
            0.0 ~ 1.0
        """

        throttle = (
            target_speed /
            config.MAX_SPEED
        )

        throttle = max(
            config.MIN_THROTTLE,
            min(
                config.MAX_THROTTLE,
                throttle
            )
        )

        return round(throttle, 2)



    def _calculate_steer(
        self,
        steering_angle: float
    ) -> float:
        """
        转向角转换。

        输入：
            -30 ~ 30 degree

        输出：
            -1.0 ~ 1.0
        """

        steer = steering_angle / config.MAX_STEER_ANGLE

        steer = max(
            -1.0,
            min(1.0, steer)
        )

        return round(steer, 2)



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
        # 检查未知指令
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
        # 正常速度和转向计算
        # ==========================

        throttle = self._calculate_throttle(
            command.target_speed
        )

        steer = self._calculate_steer(
            command.steering_angle
        )



        # ==========================
        # 正常行驶
        # ==========================
        if command.action == Action.MOVE:

            control = VehicleControl(
                throttle=throttle,
                brake=config.NO_BRAKE,
                steer=steer
            )

            self.last_control = control

            return control



        # ==========================
        # 停车
        # ==========================
        elif command.action == Action.STOP:

            control = VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )

            self.last_control = control

            return control



        # ==========================
        # 紧急停车
        # ==========================
        elif command.action == Action.EMERGENCY_STOP:

            control = VehicleControl(
                throttle=config.MIN_THROTTLE,
                brake=config.FULL_BRAKE,
                steer=config.CENTER_STEER
            )

            self.last_control = control

            return control