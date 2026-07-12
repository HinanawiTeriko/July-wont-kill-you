"""
主入口 — 模拟队友输入并调用 Qwen 模型进行自动驾驶决策。
"""

from teammate_simulator import (
    simulate_teammate_input,
    run_inference,
    SYSTEM_MESSAGES,
)

if __name__ == "__main__":
    # Step 1: 模拟接收队友程序传来的输入（图片 + 语音指令）
    teammate_input = simulate_teammate_input(scenario=0)

    print(f"[Teammate → 本车] 图片: {teammate_input['image_path']}")
    print(f"[Teammate → 本车] 指令: {teammate_input['driver_command']}")

    # Step 2: 将输入送入 Qwen 模型推理
    print("[本车 → Qwen] 推理中...")
    response = run_inference(
        teammate_input["image_path"],
        teammate_input["driver_command"],
        SYSTEM_MESSAGES,
    )

    # Step 3: 打印 Qwen 输出
    print(f"[Qwen → 本车] 决策结果:\n{response}")
