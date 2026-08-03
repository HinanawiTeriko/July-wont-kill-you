import csv
import os

# 你的原始指令集绝对路径
src_path = r"C:\Users\wuqiy\Desktop\competition  project\July-wont-kill-you\tests\05_dataset\instruction_sets\instruction_sets.csv"
out_path = "voice_case.csv"

# 判断文件是否存在
if not os.path.exists(src_path):
    print("找不到原始指令文件，检查路径是否正确")
else:
    out_data = []
    # 输出表头
    header = ["case_id", "audio_path", "ref_text", "scene_type", "min_confidence", "remark"]
    out_data.append(header)

    # 读取原始表格（gbk中文编码）
    with open(src_path, "r", encoding="gbk") as f_in:
        reader = csv.DictReader(f_in)
        for row in reader:
            cid = row["用例ID"]
            line = [
                cid,
                f"./audio/{cid}.wav",
                row["指令内容"],
                row["场景分类"],
                "0.95",
                row["备注"]
            ]
            out_data.append(line)

    # 写入测试用例表
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f_out:
        csv.writer(f_out).writerows(out_data)

    # 自动创建audio文件夹
    os.makedirs("audio", exist_ok=True)
    print("转换完成！生成 voice_case.csv 和 audio 文件夹")
