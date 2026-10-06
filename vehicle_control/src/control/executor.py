"""
车辆执行器（Mock）。

当前版本：
用于测试控制模块输出，
通过 print() 模拟执行 VehicleControl。

说明：
本模块仅用于控制模块独立测试，
实际车辆控制将由执行层或 CARLA 接口模块负责。
"""

from src.control.command import VehicleControl


class VehicleExecutor:
    """
    车辆执行器。

    功能：
        接收 VehicleControl，
        执行车辆控制。

    当前版本：
        使用 print() 模拟执行。

    后续版本：
        接入 CARLA。
    """

    def execute(self, control: VehicleControl):
        """
        执行车辆控制。

        参数：
            control (VehicleControl):
                控制器输出的控制参数。
        """
        print("发送车辆控制:")
        print(f"Throttle={control.throttle}")
        print(f"Brake={control.brake}")
        print(f"Steer={control.steer}")