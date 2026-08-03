import csv
import time
import torch
import librosa
import numpy as np
from pathlib import Path
from modelscope import AutoModelForSpeechSeq2Seq, AutoProcessor

# ==========================================
# 1. 配置路径
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = str(BASE_DIR / "ASR_model/model")  # 指向本地模型
CSV_PATH = str(BASE_DIR / "voice_case.csv")
OUTPUT_REPORT = str(BASE_DIR / "asr_report_modelscope.csv")

print("正在加载 ASR 模型（使用 modelscope 方式）...")
print(f"模型路径: {MODEL_DIR}")

# 使用 modelscope 加载（它会自动处理 trust_remote_code）
# 注意：modelscope 会自动从 Hugging Face 或 ModelScope 仓库拉取缺失的代码文件
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.float32,  # CPU 用 float32
)
processor = AutoProcessor.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    fix_mistral_regex=True,
)

print("模型加载完成！")

# ==========================================
# 2. 推理函数
# ==========================================
def transcribe_audio(audio_path):
    # 读取音频
    wav, sr = librosa.load(audio_path, sr=16000)
    if len(wav.shape) > 1:
        wav = wav.mean(axis=1)
    
    # 处理
    inputs = processor(audio=wav.astype(np.float32), text="", return_tensors="pt")
    input_features = inputs["input_features"]
    
    # 处理掩码
    if "input_features_mask" in inputs and inputs["input_features_mask"] is not None:
        mask = inputs["input_features_mask"]
    else:
        time_len = input_features.shape[-1]
        mask = torch.ones((input_features.shape[0], time_len), dtype=torch.long)
    
    # 获取 bos_token_id
    if hasattr(processor, 'tokenizer') and processor.tokenizer.bos_token_id is not None:
        bos_token_id = processor.tokenizer.bos_token_id
    else:
        bos_token_id = 151643  # Qwen 默认值
    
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
# 3. WER 计算（归一化版本）
# ==========================================
def calc_wer(ref, pred):
    import re

    def normalize(text):
        cn_num = {
            "零": "0", "一": "1", "二": "2", "三": "3", "四": "4",
            "五": "5", "六": "6", "七": "7", "八": "8", "九": "9",
            "十": "10", "百": "100", "千": "1000"
        }
        for cn, num in cn_num.items():
            text = text.replace(cn, num)
        text = text.replace("千米每小时", "km/h")
        text = text.replace("公里每小时", "km/h")
        text = re.sub(r'[，。、！？；：\'\"]', ' ', text)
        return text.strip()

    ref_norm = normalize(ref)
    pred_norm = normalize(pred)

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

    if len(ref_norm) == 0:
        return 1.0
    return edit_dist(ref_norm, pred_norm) / len(ref_norm)

# ==========================================
# 4. 主测试循环
# ==========================================
def main():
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
        audio_path = str(BASE_DIR / item["audio_path"])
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

    with open(OUTPUT_REPORT, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(output)

    print("\n===== ASR 测试完成 =====")
    print(f"总用例：{total}")
    print(f"通过（WER≤5%）：{pass_num}")
    print(f"通过率：{pass_num/total*100:.1f}%")
    print(f"报告已生成：{OUTPUT_REPORT}")

if __name__ == "__main__":
    main()
