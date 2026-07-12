#type: ignore
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "decision/models/Qwen2.5-VL-3B-Instruct",
    torch_dtype = torch.float16,
    device_map = "auto"
)

# print(model.__class__.__name__)

system_messages1 = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": '''你是一个动漫图片分析员。
你的任务是分析输入的动漫图片，然后输出对内容的解析。
你必须严格遵守一下json格式输出, 不得包含其他文字:
{
    "character": "对图片中人物装饰物和服饰的描述",
    "action": "对图片中人物动作的描述",
    "scene": "对图片中场景的描述"
}
输出规则:
1. 用简短的短语和单个词语描述
2. 对于图片中没有的元素，输出"None"'''
            }
        ]
    }
]

system_messages2 = [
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




user_messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "decision/images/test_img/contryside_no_car.png"
            },
            {
                "type": "text",
                "text": "向前直行"
            }
        ]
    }
]

messages = system_messages2 + user_messages



processor = AutoProcessor.from_pretrained(
    "decision/models/Qwen2.5-VL-3B-Instruct"
)


text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = processor(
    text = [text],
    images = "decision/images/test_img/contryside_no_car.png",
    padding = True,
    return_tensors = "pt"
)


generated_ids = model.generate(
    **inputs,
    max_new_tokens=128
)

generated_ids_trimmed = [
    out_ids[len(in_ids):]
    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]

responses = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_token=True,
    clean_up_tokenization_spaces=False
)
print('\n\n\n')
print(responses[0])