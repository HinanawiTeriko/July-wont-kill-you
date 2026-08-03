import sys
import csv
import os

# 项目根目录
root = r"C:\Users\wuqiy\Desktop\competition  project\July-wont-kill-you"
sys.path.insert(0, root)

from ASR_model.main import ASREngine

# 关键改动：指定checkpoint-7200微调权重
asr_engine = ASREngine(
    model_path="./ASR_model/model",
    finetune_ckpt="./ASR_model/checkpoints/checkpoint-7200",
    device="cpu"
)

# 下面calc_wer、main函数完全保留，不用修改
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
    dist = edit_dist(ref, pred)
    return dist / len(ref)

def main():
    case_list = []
    with open("voice_case.csv", "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_list.append(row)

    output = [["用例ID","场景分类","标准文本","ASR识别结果","WER字错率","是否通过"]]
    pass_num = 0
    total = len(case_list)

    for item in case_list:
        cid = item["case_id"]
        audio = item["audio_path"]
        ref_txt = item["ref_text"]
        scene = item["scene_type"]

        pred_txt = asr_engine.transcribe(audio)
        wer = calc_wer(ref_txt, pred_txt)
        pass_flag = wer <= 0.05
        if pass_flag:
            pass_num += 1

        output.append([cid, scene, ref_txt, pred_txt, round(wer,4), "通过" if pass_flag else "失败"])

    with open("asr_report.csv", "w", newline="", encoding="utf-8-sig") as f_out:
        csv.writer(f_out).writerows(output)

    print("==== ASR测试完成 ====")
    print(f"总用例：{total}")
    print(f"通过：{pass_num}")
    print(f"通过率：{pass_num/total*100:.1f}%")
    print("报告：asr_report.csv")

if __name__ == "__main__":
    main()
