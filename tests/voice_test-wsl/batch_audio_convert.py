import os
import soundfile as sf
import librosa
import numpy as np

def batch_convert_standard_wav(input_folder: str, output_folder: str, target_sr=16000):
    # 创建输出文件夹，不存在则自动生成
    os.makedirs(output_folder, exist_ok=True)
    # 遍历输入目录所有文件
    file_list = os.listdir(input_folder)
    total = len([f for f in file_list if f.lower().endswith(".wav")])
    count = 0
    print(f"检测到待转换音频总数：{total}")

    for filename in file_list:
        # 只处理wav文件，忽略大小写后缀 .WAV / .wav
        if not filename.lower().endswith(".wav"):
            continue
        count += 1
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)

        try:
            # 读取原始音频
            audio_data, raw_sr = sf.read(input_path)
            # 立体声转单声道
            if len(audio_data.shape) == 2:
                audio_data = np.mean(audio_data, axis=1)
            # 重采样到16kHz
            if raw_sr != target_sr:
                audio_data = librosa.resample(audio_data, orig_sr=raw_sr, target_sr=target_sr)
            # 导出标准16k单声道wav
            sf.write(output_path, audio_data, target_sr)
            print(f"[{count}/{total}] 完成：{filename} | 原采样率{raw_sr}Hz → {target_sr}Hz")
        except Exception as e:
            print(f"[{count}/{total}] 失败：{filename}，错误信息：{str(e)}")

# ===================== 配置区域（只改这里）=====================
INPUT_DIR = "C:/Users/wuqiy/Desktop/competition  project/July-wont-kill-you/tests/voice_test/raw_audio"
OUTPUT_DIR = "C:/Users/wuqiy/Desktop/competition  project/July-wont-kill-you/tests/voice_test/fixed_audio"

# ==============================================================
if __name__ == "__main__":
    batch_convert_standard_wav(INPUT_DIR, OUTPUT_DIR)
    print("\n全部转换流程结束！标准音频已保存至：", OUTPUT_DIR)
