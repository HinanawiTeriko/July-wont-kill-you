import os
import librosa
import soundfile as sf
import numpy as np

def process_wav(input_path, output_path):
    TARGET_SR = 16000
    BLOCK_LEN = 16000
    # 读取音频
    audio, sr = sf.read(input_path)
    # 立体声转单声道
    if len(audio.shape) > 1:
        audio = audio.mean(axis=-1)
    # 强制重采样至16000
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    # 补齐到16000整数长度
    pad_num = (BLOCK_LEN - len(audio) % BLOCK_LEN) % BLOCK_LEN
    audio = np.pad(audio, (0, pad_num), mode="constant")
    # 写入原目录覆盖
    sf.write(output_path, audio, TARGET_SR)
    print(f"处理完成: {os.path.basename(input_path)}")

if __name__ == "__main__":
    audio_dir = "./audio"
    for fname in os.listdir(audio_dir):
        if fname.lower().endswith(".wav"):
            full_in = os.path.join(audio_dir, fname)
            full_out = os.path.join(audio_dir, fname)
            process_wav(full_in, full_out)
    print("全部音频重处理完毕")
