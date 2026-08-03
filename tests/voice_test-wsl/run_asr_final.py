import csv
import re
import time
import torch
import librosa
import numpy as np
from pathlib import Path
from qwen_asr import Qwen3ASRModel

# ==========================================
# 1. 配置路径
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = str(BASE_DIR / "ASR_model/model")
LORA_DIR = str(BASE_DIR / "ASR_model/checkpoints/checkpoint-7200")
CSV_PATH = str(BASE_DIR / "voice_case.csv")
OUTPUT_REPORT = str(BASE_DIR / "asr_report_final.csv")

print("正在加载 Qwen3-ASR 基础模型...")
print(f"模型路径: {MODEL_DIR}")
model = Qwen3ASRModel.from_pretrained(MODEL_DIR)
print("基础模型加载完成！")

# ==========================================
# 2. 加载 LoRA 微调权重（失败则降级到基础模型）
# ==========================================
print(f"正在加载 LoRA 微调权重: {LORA_DIR}")
try:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, LORA_DIR)
    model = model.merge_and_unload()
    print("LoRA 加载成功！使用微调模型。")
except ImportError:
    print("peft 库未安装，使用基础模型。")
except Exception as e:
    print(f"LoRA 加载失败（使用基础模型）: {e}")

# ==========================================
# 3. 中文数字转阿拉伯数字（通用转换）
# ==========================================
def chinese_to_arabic(chinese_num):
    """将中文数字转换为阿拉伯数字，支持0~9999"""
    if not chinese_num:
        return chinese_num
    
    num_map = {
        '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
        '五': 5, '六': 6, '七': 7, '八': 8, '九': 9
    }
    unit_map = {
        '十': 10,
        '百': 100,
        '千': 1000,
    }
    
    result = 0
    temp = 0
    for char in chinese_num:
        if char in num_map:
            temp = num_map[char]
        elif char in unit_map:
            if temp == 0 and char == '十':
                temp = 1
            result += temp * unit_map[char]
            temp = 0
        else:
            if temp > 0 or result > 0:
                result += temp
                return str(result) + chinese_num[chinese_num.index(char):]
            return chinese_num
    result += temp
    return str(result)

# ==========================================
# 4. 归一化函数
# ==========================================
def normalize(text):
    # 1. 先处理单位
    text = text.replace("千米每小时", "km/h")
    text = text.replace("公里每小时", "km/h")
    text = text.replace("千米", "km")
    text = text.replace("公里", "km")
    
    # 2. 再转换中文数字
    def replace_chinese_number(match):
        return chinese_to_arabic(match.group(0))
    
    text = re.sub(r'[零一二三四五六七八九十百千]+', replace_chinese_number, text)
    
    # 3. 清除所有标点符号，并删除所有空格
    text = re.sub(r'[，。、！？；：\'\",.\!\?;:]', ' ', text)
    text = re.sub(r'\s+', '', text)  # 这里改成 ''，删除所有空格
    return text.strip()
# ==========================================
# 5. WER 计算
# ==========================================
def calc_wer(ref, pred):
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
# 6. 推理函数
# ==========================================
def transcribe_audio(audio_path):
    result = model.transcribe(audio=audio_path, language="Chinese")
    if result and len(result) > 0:
        return result[0].text
    return ""

# ==========================================
# 7. 主测试循环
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
