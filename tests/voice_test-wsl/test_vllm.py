import csv
import time
from pathlib import Path
from qwen_asr import Qwen3ASRModel

# ===== 配置 =====
MODEL_DIR = Path(__file__).resolve().parent.parent / "ASR_model/model"
CSV_PATH = Path(__file__).resolve().parent / "voice_case.csv"
OUTPUT_REPORT = Path(__file__).resolve().parent / "asr_report_vllm.csv"

# ===== 加载模型（只加载一次） =====
print("正在加载 vLLM ASR 模型...")
model = Qwen3ASRModel.LLM(
    model=str(MODEL_DIR),
    gpu_memory_utilization=0.7,
    max_model_len=2048,
    max_num_seqs=1,
    max_new_tokens=256,
)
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

# ===== 批量测试 =====
def main():
    # 读取测试用例
    cases = []
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append(row)

    output = [["用例ID", "场景分类", "标准文本", "vLLM识别结果", "WER", "是否通过", "延迟(ms)"]]
    pass_num = 0

    for idx, item in enumerate(cases):
        cid = item["case_id"]
        audio_path = str(Path(__file__).resolve().parent / item["audio_path"])
        ref_txt = item["ref_text"]
        scene = item["scene_type"]

        print(f"[{idx+1}/{len(cases)}] 正在识别: {cid}")

        # 推理并计时
        t0 = time.perf_counter()
        results = model.transcribe(audio=audio_path, language="Chinese")
        latency_ms = (time.perf_counter() - t0) * 1000

        pred_txt = results[0].text if results else ""
        wer = calc_wer(ref_txt, pred_txt)
        passed = wer <= 0.05
        if passed:
            pass_num += 1

        output.append([cid, scene, ref_txt, pred_txt, round(wer, 4), "通过" if passed else "失败", round(latency_ms, 2)])

        # 每 10 条打印一次汇总
        if (idx + 1) % 10 == 0:
            print(f"  已完成 {idx+1}/{len(cases)}，当前通过率 {pass_num/(idx+1)*100:.1f}%")

    # 写入报告
    with open(OUTPUT_REPORT, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(output)

    print("\n===== ASR vLLM 测试完成 =====")
    print(f"总用例：{len(cases)}")
    print(f"通过（WER≤5%）：{pass_num}")
    print(f"通过率：{pass_num/len(cases)*100:.1f}%")
    print(f"报告已保存：{OUTPUT_REPORT}")

if __name__ == "__main__":
    main()