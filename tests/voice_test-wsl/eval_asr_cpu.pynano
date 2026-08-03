import sys
import csv
import time
from pathlib import Path

# 将当前目录（voice_test）加入 Python 路径，这样就能找到 ASR_model 模块
root = str(Path(__file__).resolve().parent)  # 就是 /home/wuqiyue/.../voice_test
sys.path.insert(0, root)

from ASR_model.main import ASREngine

# ===== 配置 =====
# 模型和微调权重都在当前目录下的 ASR_model 里
MODEL_PATH = "./ASR_model/model"
FINETUNE_CKPT = "./ASR_model/checkpoints/checkpoint-7200"
CSV_PATH = "./voice_case.csv"
OUTPUT_REPORT = "./asr_report_cpu.csv"

print("正在加载 ASR 模型（CPU 模式）...")
asr_engine = ASREngine(model_path=MODEL_PATH, device="cpu", finetune_ckpt=FINETUNE_CKPT)
print("模型加载完成")

# ===== 计算 WER =====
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

# ===== 主函数 =====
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
        audio_path = item["audio_path"]  # 已经是相对路径，如 ./audio/s1-001.wav
        ref_txt = item["ref_text"]
        scene = item["scene_type"]

        print(f"[{idx+1}/{total}] 识别: {cid}")
        pred_txt = asr_engine.transcribe(audio_path)
        wer = calc_wer(ref_txt, pred_txt)
        passed = wer <= 0.05
        if passed:
            pass_num += 1

        output.append([cid, scene, ref_txt, pred_txt, round(wer, 4), "通过" if passed else "失败"])

        if (idx + 1) % 10 == 0:
            print(f"  已完成 {idx+1}/{total}，当前通过率 {pass_num/(idx+1)*100:.1f}%")

    with open(OUTPUT_REPORT, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(output)

    print("\n===== ASR CPU 测试完成 =====")
    print(f"总用例：{total}")
    print(f"通过（WER≤5%）：{pass_num}")
    print(f"通过率：{pass_num/total*100:.1f}%")
    print(f"报告已生成：{OUTPUT_REPORT}")

if __name__ == "__main__":
    main()
