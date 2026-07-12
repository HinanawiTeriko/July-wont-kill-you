from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained(
    "decision/models/Qwen2.5-VL-3B-Instruct"
)

print(type(processor))
print(processor)