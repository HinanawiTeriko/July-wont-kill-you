"""
parser.py

负责将决策模块发送的 JSON
转换为 VehicleCommand
"""

from src.control.command import (
    Action,
    VehicleCommand
)


class CommandParser:
    """
    JSON指令解析器
    """


    def parse(
        self,
        data: dict
    ) -> VehicleCommand:
        """
        JSON
        ↓
        VehicleCommand
        """


        action_str = data.get(
            "action",
            "STOP"
        )


        try:

            action = Action(
                action_str
            )

        except ValueError:

            print(
                f"未知动作: {action_str}"
            )

            action = Action.STOP



        command = VehicleCommand(

            action=action,

            target_speed=data.get(
                "target_speed",
                0.0
            ),

            current_speed=data.get(
                "current_speed",
                0.0
            ),

            steering_angle=data.get(
                "steering_angle",
                0.0
            ),

            emergency_stop=data.get(
                "emergency_stop",
                False
            ),

            priority=data.get(
                "priority",
                50
            )

        )


        return command