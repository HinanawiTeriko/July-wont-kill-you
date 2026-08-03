import os
import torch
import shutil
from transformers import AutoModelForSpeechSeq2Seq

# 配置路径
OLD_MODEL_DIR = "./ASR_model/model"
NEW_MODEL_DIR = "./ASR_model/model_new"

def convert_prefix(state_dict):
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith("thinker."):
            new_k = k.replace("thinker.", "model.", 1)
            new_state[new_k] = v
        else:
            new_state[k] = v
    return new_state

if __name__ == "__main__":
    print("加载旧版权重...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        OLD_MODEL_DIR,
        trust_remote_code=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    old_sd = model.state_dict()

    print("转换权重前缀 thinker. → model.")
    new_sd = convert_prefix(old_sd)
    model.load_state_dict(new_sd, strict=False)

    # 核心修复：清理非法generation配置，解决保存报错
    gen_cfg = model.generation_config
    # 移除temperature，或开启do_sample，这里直接删掉temperature最稳妥
    if hasattr(gen_cfg, "temperature"):
        delattr(gen_cfg, "temperature")
    # 强制关闭采样，使用贪心解码
    gen_cfg.do_sample = False
    gen_cfg.temperature = None

    print(f"保存新权重至 {NEW_MODEL_DIR}")
    os.makedirs(NEW_MODEL_DIR, exist_ok=True)
    model.save_pretrained(NEW_MODEL_DIR)

    # 复制处理器配置文件
    for fname in os.listdir(OLD_MODEL_DIR):
        if fname.endswith((".json", ".txt", ".vocab", ".model")):
            src = os.path.join(OLD_MODEL_DIR, fname)
            dst = os.path.join(NEW_MODEL_DIR, fname)
            shutil.copy2(src, dst)
    print("权重转换全部完成！")
    print("操作提示：")
    print("1. mv ./ASR_model/model ./ASR_model/model_backup_old")
    print("2. mv ./ASR_model/model_new ./ASR_model/model")
