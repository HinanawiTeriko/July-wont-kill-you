import csv
import time
import torch
import librosa
import numpy as np
from pathlib import Path
from transformers import AutoModel, AutoProcessor

# ==========================================
# 1. 直接从团队 getmodel.py 复制的官方加载逻辑
# ==========================================
def load_qwen3asr(model_path, use_local_only=True, trust_remote=True):
    model = AutoModel.from_pretrained(
        model_path,
        local_files_only=use_local_only,
        trust_remote_code=trust_remote,
        device_map="auto",        # 自动分配设备（有GPU用GPU，没有就用CPU）
        torch_dtype="auto",       # 自动选择精度
        low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(
        model_path,
        fix_mistral_regex=True,   # 团队特意加的修复参数
        local_files_only=use_local_only,
        trust_remote_code=trust_remote,
    )
    return model, processor

# ==========================================
# 2. 配置路径（全都用相对路径，就在当前目录）
# ==========================================
MODEL_PATH = "./ASR_model/model"
CSV_PATH = "./voice_case.csv"
OUTPUT_REPORT = "./asr_report_official.csv"

print("正在加载 ASR 模型（使用团队官方加载方式）...")
model, processor = load_qwen3asr(MODEL_PATH)

# 获取模型实际所在的设备（CPU 或 GPU）
model_device = next(model.parameters()).device
print(f"模型加载完成，运行设备: {model_device}")

# ==========================================
# 3. 推理函数（自动处理 input_features_mask）
# ==========================================
def transcribe_audio(audio_path):
    # 读取音频
    wav, sr = librosa.load(audio_path, sr=16000)
    if len(wav.shape) > 1:
        wav = wav.mean(axis=1)
    
    # 处理器提取特征
    inputs = processor(audio=wav.astype(np.float32), text="", return_tensors="pt")
    
    # 将特征移到模型所在设备
    input_features = inputs["input_features"].to(model_device)
    
    # 处理掩码（如果处理器没生成，就手动补全）
    if "input_features_mask" in inputs and inputs["input_features_mask"] is not None:
        mask = inputs["input_features_mask"].to(model_device)
    else:
        time_len = input_features.shape[-1]
        mask = torch.ones((input_features.shape[0], time_len), dtype=torch.long, device=model_device)

    # 获取 BOS token ID
    if hasattr(processor, 'tokenizer') and processor.tokenizer.bos_token_id is not None:
        bos_token_id = processor.tokenizer.bos_token_id
    else:
        bos_token_id = 151643  # Qwen 通用值

    # 生成识别结果
    with torch.no_grad():
        pred_ids = model.generate(
            input_features=input_features,
            input_features_mask=mask,
            max_new_tokens=200,
            bos_token_id=bos_token_id,
        )
    text = processor.decode(pred_ids[0], skip_special_tokens=True)
    return text

# ==========================================
# 4. WER 计算函数
# ==========================================
def calc_wer(ref, pred):
    def edit_dist(a, b):
        m, n = len(a), len(b)
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(m+1):
            dp[i][0] = i
        for j in range(n+1):
            dp[0][j] = j
        for i in range(1, m+1):
            for j in range(1, n+1):
                if a[i-1] == b[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        return dp[m][n]
    if len(ref) == 0:
        return 1.0
    return edit_dist(ref, pred) / len(ref)

# ==========================================
# 5. 主测试循环（读取 CSV，批量识别）
# ==========================================
def main():
    # 读取测试用例
    cases = []
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append(row)

    output = [["用例ID", "场景分类", "标准文本", "ASR识别结果", "WER", "是否通过"]]
    pass_num = 0
    total = len(cases)

    for idx, item in enumerate(cases):
        cid = item["case_id"]
        audio_path = item["audio_path"]  # 例如 ./audio/s1-001.wav
        ref_txt = item["ref_text"]
        scene = item["scene_type"]

        print(f"[{idx+1}/{total}] 识别: {cid}")
        try:
            pred_txt = transcribe_audio(audio_path)
        except Exception as e:
            print(f"  识别失败: {e}")
            pred_txt = "[ERROR]"

        wer = calc_wer(ref_txt, pred_txt)
        passed = wer <= 0.05
        if passed:
            pass_num += 1

        output.append([cid, scene, ref_txt, pred_txt, round(wer, 4), "通过" if passed else "失败"])

        if (idx + 1) % 10 == 0:
            print(f"  进度: {idx+1}/{total}，当前通过率 {pass_num/(idx+1)*100:.1f}%")

    # 保存报告
    with open(OUTPUT_REPORT, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(output)

    print("\n===== ASR 官方加载测试完成 =====")
    print(f"总用例：{total}")
    print(f"通过（WER≤5%）：{pass_num}")
    print(f"通过率：{pass_num/total*100:.1f}%")
    print(f"报告已生成：{OUTPUT_REPORT}")

if __name__ == "__main__":
    main()
