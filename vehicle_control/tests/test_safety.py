"""
测试安全检查模块
"""

import sys
from pathlib import Path

# 将项目根目录加入 Python 搜索路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.control.safety import SafetyChecker
from src.control.command import VehicleCommand, Action


def main():
    safety = SafetyChecker()

    print("====== 测试正常速度 ======")
    cmd = VehicleCommand(
        action=Action.FORWARD,
        target_speed=30
    )
    print("检查前：", cmd)
    cmd = safety.check(cmd)
    print("检查后：", cmd)

    print("\n====== 测试超速 ======")
    cmd = VehicleCommand(
        action=Action.FORWARD,
        target_speed=120
    )
    print("检查前：", cmd)
    cmd = safety.check(cmd)
    print("检查后：", cmd)

    print("\n====== 测试负速度 ======")
    cmd = VehicleCommand(
        action=Action.FORWARD,
        target_speed=-20
    )
    print("检查前：", cmd)
    cmd = safety.check(cmd)
    print("检查后：", cmd)


if __name__ == "__main__":
    main()