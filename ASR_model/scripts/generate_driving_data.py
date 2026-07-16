import csv, json, os, subprocess, asyncio, random, math
import numpy as np
import soundfile as sf

INSTRUCTION_CSV = "/root/July-wont-kill-you/ASR_model/data/driving_instructions.csv"
OUTPUT_DIR = "/root/autodl-tmp/data/driving_dataset"
os.makedirs(f"{OUTPUT_DIR}/clean", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/noisy", exist_ok=True)

# 读取指令表
instructions = []
with open(INSTRUCTION_CSV, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["语音指令"].strip():
            instructions.append(row)

print(f"共 {len(instructions)} 条指令")

# 噪声生成函数
def generate_noise(duration_sec, noise_type="engine", sr=16000):
    n = int(duration_sec * sr)
    if noise_type == "engine":
        t = np.arange(n) / sr
        noise = 0.3 * np.sin(2*np.pi*80*t) + 0.15 * np.sin(2*np.pi*160*t)
        noise += np.random.randn(n) * 0.05
    elif noise_type == "wind":
        t = np.arange(n) / sr
        noise = np.random.randn(n) * 0.3
        b, a = 1, [1, -0.9]
        for i in range(1, n):
            noise[i] += a[1]*noise[i-1] if i>0 else 0
        noise *= 0.5
    elif noise_type == "rain":
        noise = np.random.randn(n) * 0.4
        noise = np.clip(noise, -0.5, 0.5)
    elif noise_type == "road":
        noise = np.random.randn(n) * 0.2
        b, a = 1, [1, -0.85]
        for i in range(1, n):
            noise[i] += a[1]*noise[i-1] if i>0 else 0
    elif noise_type == "music":
        t = np.arange(n) / sr
        noise = 0.1 * (np.sin(2*np.pi*440*t) + np.sin(2*np.pi*554*t) + np.sin(2*np.pi*659*t))
    elif noise_type == "traffic":
        noise = np.random.randn(n) * 0.35
        impulse = np.zeros(n)
        impulse[::sr//2] = 0.5
        noise += impulse[:n]
    else:
        noise = np.random.randn(n) * 0.1
    noise = noise / (np.max(np.abs(noise)) + 1e-6)
    return noise.astype(np.float32)

# 提取噪音类型
def parse_noise_env(env_str):
    if not env_str:
        return ["engine"]
    envs = []
    if "空调" in env_str or "风噪" in env_str: envs.append("wind")
    if "雨" in env_str: envs.append("rain")
    if "交通" in env_str or "喇叭" in env_str: envs.append("traffic")
    if "施工" in env_str or "机械" in env_str: envs.append("road")
    if "音乐" in env_str or "广播" in env_str: envs.append("music")
    if not envs: envs.append("engine")
    return envs

def mix_noise(clean, noise, snr_db):
    clean = clean.astype(np.float64)
    noise = noise.astype(np.float64)
    clean_power = np.mean(clean**2) + 1e-10
    noise_power = np.mean(noise**2) + 1e-10
    target_noise_power = clean_power / (10**(snr_db/10))
    scaling = np.sqrt(target_noise_power / noise_power)
    mixed = clean + noise * scaling
    mixed = np.clip(mixed, -1.0, 1.0)
    return mixed.astype(np.float32)

async def generate_single(idx, row):
    text = row["语音指令"]
    env_str = row["噪音环境"]
    noise_types = parse_noise_env(env_str)
    prefix = f"instr_{idx:03d}"
    
    # 1. 生成干净 TTS
    clean_path = f"{OUTPUT_DIR}/clean/{prefix}.wav"
    if not os.path.exists(clean_path):
        proc = await asyncio.create_subprocess_exec(
            "edge-tts", "--voice", "zh-CN-XiaoxiaoNeural",
            "--text", text, "--write-media", clean_path,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL
        )
        await proc.wait()
    
    if not os.path.exists(clean_path) or os.path.getsize(clean_path) < 1000:
        return []
    
    # 读取 TTS 生成结果
    clean_audio, sr = sf.read(clean_path)
    if len(clean_audio) < 100:
        return []
    if len(clean_audio.shape) > 1:
        clean_audio = clean_audio.mean(axis=1)
    
    entries = []
    # 2. 生成干净版
    entries.append({"audio": clean_path, "text": f"language Chinese<asr_text>{text}"})
    
    # 3. 生成各 SNR 混噪版
    for snr in [15, 10, 5]:
        for noise_type in noise_types:
            noise = generate_noise(len(clean_audio)/sr, noise_type, sr)
            noisy = mix_noise(clean_audio, noise, snr)
            noisy_path = f"{OUTPUT_DIR}/noisy/{prefix}_{noise_type}_snr{snr}.wav"
            sf.write(noisy_path, noisy, sr)
            entries.append({
                "audio": noisy_path,
                "text": f"language Chinese<asr_text>{text}",
                "snr": snr, "noise_type": noise_type
            })
    
    if idx % 10 == 0:
        print(f"  进度: {idx}/{len(instructions)}")
    
    return entries

async def main():
    all_entries = []
    for idx, row in enumerate(instructions):
        entries = await generate_single(idx, row)
        all_entries.extend(entries)
    
    # 写入 JSONL
    jsonl_path = f"{OUTPUT_DIR}/driving_train.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for e in all_entries:
            f.write(json.dumps({"audio": e["audio"], "text": e["text"]}, ensure_ascii=False) + "\n")
    
    print(f"\n生成完成！")
    print(f"  干净音频: {len([e for e in all_entries if 'noise_type' not in e])} 条")
    print(f"  混噪音频: {len([e for e in all_entries if 'noise_type' in e])} 条")
    print(f"  总计: {len(all_entries)} 条")
    print(f"  JSONL: {jsonl_path}")

if __name__ == "__main__":
    asyncio.run(main())
