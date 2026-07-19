from transformers import AutoModel, AutoProcessor

def load_qwen3asr(model_path, use_local_only=True, trust_remote=True):
    """
    加载 Qwen3-ASR 模型和处理器，不依赖官方包装类。
    """
    # 加载模型
    model = AutoModel.from_pretrained(
        model_path,
        local_files_only=use_local_only,
        trust_remote_code=trust_remote,   # 旧版需要；新版若原生支持可设为 False
        device_map="auto",                # 自动分配设备
        torch_dtype="auto",               # 自动选择 dtype（通常为 bfloat16）
        low_cpu_mem_usage=True,           # 减少内存占用
    )

    # 加载处理器（含特征提取器和 tokenizer）
    processor = AutoProcessor.from_pretrained(
        model_path,
        fix_mistral_regex=True,           # 官方代码中固定使用的参数
        local_files_only=use_local_only,
        trust_remote_code=trust_remote,
    )

    return model, processor

# 使用示例
model, processor = load_qwen3asr("/home/catking/July-wont-kill-you/ASR_model/model")