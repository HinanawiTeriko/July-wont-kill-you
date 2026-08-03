import csv
import edge_tts

def gen_voice():
    with open("voice_case.csv", "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row["ref_text"]
            save_path = row["audio_path"]
            # 微软标准中文女声
            voice = "zh-CN-YunyangNeural"
            communicate = edge_tts.Communicate(text, voice)
            # save_sync 同步方法，不需要 await
            communicate.save_sync(save_path)
            print(f"已生成：{save_path}")

if __name__ == "__main__":
    gen_voice()
