"""
测试 parser
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.control.parser import CommandParser
from src.control.safety import SafetyChecker
from src.control.executor import VehicleExecutor


def main():

    parser = CommandParser()
    safety = SafetyChecker()
    executor = VehicleExecutor()

    while True:

        text = input("\n请输入指令：")

        if text == "exit":
            break

        cmd = parser.parse(text)

        cmd = safety.check(cmd)

        executor.execute(cmd)


if __name__ == "__main__":
    main()