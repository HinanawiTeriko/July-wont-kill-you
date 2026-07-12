"""
executor.py

车辆执行器。

功能：
    接收 VehicleControl，
    将控制参数发送给车辆。

当前版本：
    使用 print() 模拟发送。

后续：
    接入 CARLA 后，
    调用 vehicle.apply_control()。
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