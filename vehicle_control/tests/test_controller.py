"""
测试车辆控制模块
"""

import sys
from pathlib import Path

# 将项目根目录加入 Python 搜索路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.control.controller import VehicleController
from src.control.executor import VehicleExecutor
from src.control.safety import SafetyChecker


def main():
    controller = VehicleController()
    safety = SafetyChecker()
    executor = VehicleExecutor()

    print("====== 测试前进 ======")
    cmd = controller.forward()
    cmd = safety.check(cmd)
    executor.execute(cmd)

    print("\n====== 测试左转 ======")
    cmd = controller.left()
    cmd = safety.check(cmd)
    executor.execute(cmd)

    print("\n====== 测试右转 ======")
    cmd = controller.right()
    cmd = safety.check(cmd)
    executor.execute(cmd)

    print("\n====== 测试停车 ======")
    cmd = controller.stop()
    cmd = safety.check(cmd)
    executor.execute(cmd)


if __name__ == "__main__":
    main()