"""
说明：

当前 Parser 仅用于控制模块独立测试。

团队接口确定后，
将根据接口重新实现，
或直接废弃。
"""

from src.control.controller import VehicleController


class CommandParser:
    """
    文本指令解析器
    """

    def __init__(self):
        self.controller = VehicleController()

    def parse(self, text: str):
        """
        根据文本返回 VehicleCommand
        """

        text = text.strip()

        if text in ["前进", "向前", "直行"]:
            return self.controller.forward()

        elif text in ["左转", "向左"]:
            return self.controller.left()

        elif text in ["右转", "向右"]:
            return self.controller.right()

        elif text in ["停车", "停止", "刹车"]:
            return self.controller.stop()

        else:
            print(f"未知指令：{text}")
            return self.controller.stop()