"""
测试车辆控制接口
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))


from src.control.command import VehicleCommand, Action
from src.control.controller import VehicleController
from src.control.safety import SafetyChecker
from src.control.executor import VehicleExecutor


def main():

    # 创建模块
    controller = VehicleController()
    safety = SafetyChecker()
    executor = VehicleExecutor()


    # 模拟解析组发送的指令
    command = VehicleCommand(
    action=Action.RIGHT,
    target_speed=80
)


    print("收到上层指令:")
    print(command)


 # 安全检查
    command = safety.check(command)


# 控制转换
    control = controller.process(command)


    print("\n控制器输出:")
    print(control)


    # 执行
    print("\n执行:")
    executor.execute(control)



if __name__ == "__main__":
    main()