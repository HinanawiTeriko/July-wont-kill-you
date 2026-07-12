# type: ignore
"""
Teammate Input Simulator
------------------------
Simulates input from a teammate's perception/speech program (image + driver voice command),
feeds it into the Qwen2.5-VL model, and prints the autonomous driving decision output.

Can be run standalone or imported by main.py.
"""

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

# ---------------------------------------------------------------------------
# System prompt — reused from load_model.py (system_messages2)
# ---------------------------------------------------------------------------
SYSTEM_MESSAGES = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": """你是一个智能驾驶决策助手。
你的任务是分析前方道路图像和驾驶员语音指令，然后输出驾驶决策。

**你必须严格遵守以下 JSON 格式输出，不要包含任何其他文字：**
{
    "scene": "对前方场景的简短描述",
    "hazards": ["识别到的危险1", "危险2"],
    "action": "加速/减速/刹车/转向/保持",
    "reasoning": "做出该决策的推理过程",
    "driver_command": "驾驶员的语音指令内容"
}

输出规则：
1. scene 用中文简短描述，不超过20字
2. hazards 列出所有潜在危险，如果没有则输出空列表 []
3. action 只能是：加速、减速、刹车、左转、右转、保持 之一
4. reasoning 简述决策理由，不超过30字
5. driver_command 引用驾驶员的原话，如果没有则填"无"
6. 只输出 JSON，不要有任何解释性文字
7. 在无危险的情况下，优先执行用户命令的操作"""
            }
        ]
    }
]

# ---------------------------------------------------------------------------
# Simulated teammate input — multiple scenarios
# ---------------------------------------------------------------------------

SCENARIOS = [
    {
        "image_path": "decision/images/test_img/contryside_no_car.png",
        "driver_command": "向前直行"
    },
    {
        "image_path": "decision/images/test_img/contryside_no_car.png",
        "driver_command": "减速慢行"
    },
    {
        "image_path": "decision/images/test_img/1.jpg",
        "driver_command": "注意前方路况"
    },
]


def simulate_teammate_input(scenario: int = 0) -> dict:
    """
    Simulate what the teammate's perception/speech program would send.

    In the real system this would come via socket / pipe / shared memory.
    Here we return a hardcoded scenario dict.

    Args:
        scenario: index into SCENARIOS (0, 1, or 2)

    Returns:
        {"image_path": str, "driver_command": str}
    """
    idx = scenario % len(SCENARIOS)
    return SCENARIOS[idx].copy()


# ---------------------------------------------------------------------------
# Qwen inference
# ---------------------------------------------------------------------------

# Module-level cache so we don't reload the model on every call
_model = None
_processor = None


def _load_model():
    """Lazy-load the Qwen model and processor (cached after first call)."""
    global _model, _processor
    if _model is None:
        print("[Simulator] Loading Qwen2.5-VL-3B model (this may take a moment)...")
        _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "decision/models/Qwen2.5-VL-3B-Instruct",
            torch_dtype=torch.float16,
            device_map="auto"
        )
        _processor = AutoProcessor.from_pretrained(
            "decision/models/Qwen2.5-VL-3B-Instruct"
        )
        print("[Simulator] Model loaded.")
    return _model, _processor


def run_inference(image_path: str, driver_command: str,
                  system_messages: list | None = None) -> str:
    """
    Feed image + driver command to Qwen and return the model's response.

    Args:
        image_path: path to the road-scene image
        driver_command: driver's voice command text
        system_messages: optional system prompt (defaults to SYSTEM_MESSAGES)

    Returns:
        Qwen's decoded response string (should be a JSON decision)
    """
    if system_messages is None:
        system_messages = SYSTEM_MESSAGES

    model, processor = _load_model()

    user_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": driver_command}
            ]
        }
    ]

    messages = system_messages + user_messages

    # Build prompt text from chat template
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize
    inputs = processor(
        text=[text],
        images=image_path,
        padding=True,
        return_tensors="pt"
    )

    # Move to same device as model
    inputs = inputs.to(model.device)

    # Generate
    generated_ids = model.generate(**inputs, max_new_tokens=128)

    # Trim input tokens
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    # Decode
    responses = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return responses[0]


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def main():
    """Demonstrate the full pipeline: simulate teammate → Qwen → print."""
    print("=" * 60)
    print("   Teammate Input Simulator + Qwen Inference Demo")
    print("=" * 60)

    # Step 1: simulate receiving input from teammate
    teammate_input = simulate_teammate_input(scenario=1)
    print(f"\n[Teammate → 本车] 收到队友输入:")
    print(f"   图片路径: {teammate_input['image_path']}")
    print(f"   语音指令: {teammate_input['driver_command']}")

    # Step 2: feed to Qwen
    print(f"\n[本车 → Qwen] 正在推理...")
    response = run_inference(
        teammate_input["image_path"],
        teammate_input["driver_command"]
    )

    # Step 3: print result
    print(f"\n[Qwen → 本车] 驾驶决策输出:")
    print(f"   {response}")
    print("\n" + "=" * 60)
    print("   Demo complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
