"""
safety.py

安全检查模块。

功能：
    对 VehicleCommand 进行安全检查，
    包括速度限制等。
"""

from .command import VehicleCommand
from . import config


class SafetyChecker:
    """
    安全检查器。

    功能：

        对 VehicleCommand
        进行安全约束。

    当前检查：

    - 最大速度

    - 最小速度
    """
    MIN_SPEED = 0

    def check(self, command: VehicleCommand):

        # 限制速度
        if command.target_speed > config.MAX_SPEED:
            print("速度超过限制，已调整")

            command.target_speed = config.MAX_SPEED

        if command.target_speed < self.MIN_SPEED:
            print("速度异常，已调整")

            command.target_speed = self.MIN_SPEED

        return command