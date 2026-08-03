import asyncio, json, os, random
import numpy as np
import soundfile as sf

TXT = "/root/July-wont-kill-you/ASR_model/data/instructions.txt"
OUT = "/root/autodl-tmp/data/driving_dataset"
os.makedirs(f"{OUT}/clean", exist_ok=True)
os.makedirs(f"{OUT}/noisy", exist_ok=True)

with open(TXT, "r") as f:
    lines = [l.strip() for l in f if l.strip()]
print(f"指令数: {len(lines)}")

voices = [
    ("zh-CN-XiaoxiaoNeural", "标准女声"),
    ("zh-CN-YunxiNeural", "标准男声"),
    ("zh-CN-YunyeNeural", "男声自然"),
    ("zh-CN-XiaoyiNeural", "女声活泼"),
    ("zh-CN-Liaoning-XiaobeiNeural", "东北话"),
    ("zh-CN-Shaanxi-XiaoniNeural", "陕西话"),
    ("zh-CN-Sichuan-XiaomoNeural", "四川话"),
    ("zh-CN-Henan-YundengNeural", "河南话"),
    ("zh-CN-Shandong-YuntaoNeural", "山东话"),
]
rates = ["-30%", "-15%", "+0%", "+15%", "+30%"]
noise_set = ["engine", "wind", "rain", "music"]
snr_set = [15, 10, 5]

def gen_noise(dur, typ, sr=16000):
    n = int(dur * sr)
    if typ == "engine":
        t = np.arange(n)/sr
        noise = 0.3*np.sin(2*np.pi*80*t)+0.15*np.sin(2*np.pi*160*t)+np.random.randn(n)*0.05
    elif typ == "wind":
        noise = np.random.randn(n)*0.3
        for i in range(1,n): noise[i] += -0.9*noise[i-1]
    elif typ == "rain":
        noise = np.random.randn(n)*0.4
        noise = np.clip(noise, -0.5, 0.5)
    elif typ == "music":
        t = np.arange(n)/sr
        noise = 0.1*(np.sin(2*np.pi*440*t)+np.sin(2*np.pi*554*t)+np.sin(2*np.pi*659*t))
    else:
        noise = np.random.randn(n)*0.15
    noise /= (np.max(np.abs(noise))+1e-6)
    return noise.astype(np.float32)

def mix(clean, noise, snr):
    clean = clean.astype(np.float64)
    noise = noise.astype(np.float64)
    ml = min(len(clean), len(noise))
    clean, noise = clean[:ml], noise[:ml]
    cp = np.mean(clean**2)+1e-10
    npow = np.mean(noise**2)+1e-10
    scale = np.sqrt(cp/(10**(snr/10))/npow)
    return np.clip(clean+noise*scale,-1,1).astype(np.float32)

async def main():
    all_entries = []
    for idx, text in enumerate(lines):
        for v_idx, (voice, vname) in enumerate(voices):
            for r_idx, rate in enumerate(rates):
                tag = f"{idx:03d}_v{v_idx:02d}_r{r_idx:02d}"
                clean_f = f"{OUT}/clean/{tag}.wav"
                if not os.path.exists(clean_f):
                    p = await asyncio.create_subprocess_exec(
                        "timeout", "20", "edge-tts", "--voice", voice, "--rate", rate,
                        "--text", text, "--write-media", clean_f,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL)
                    await p.wait()
                if not os.path.exists(clean_f) or os.path.getsize(clean_f) < 500:
                    continue
                audio, sr = sf.read(clean_f)
                if len(audio.shape) > 1: audio = audio.mean(axis=1)
                all_entries.append({"audio":clean_f,"text":f"language Chinese<asr_text>{text}"})
                for snr in snr_set:
                    for nt in random.sample(noise_set, 2):
                        noisy = mix(audio, gen_noise(len(audio)/sr, nt, sr), snr)
                        nf = f"{OUT}/noisy/{tag}_{nt}_snr{snr}.wav"
                        sf.write(nf, noisy, sr)
                        all_entries.append({"audio":nf,"text":f"language Chinese<asr_text>{text}"})
        if (idx+1) % 5 == 0:
            print(f"进度: {idx+1}/{len(lines)} 指令, {len(all_entries)} 条")

    jp = f"{OUT}/train.jsonl"
    with open(jp, "w", encoding="utf-8") as f:
        for e in all_entries:
            f.write(json.dumps({"audio":e["audio"],"text":e["text"]},ensure_ascii=False)+"\n")
    cc = len([e for e in all_entries if "clean" in e["audio"]])
    nc = len([e for e in all_entries if "noisy" in e["audio"]])
    print(f"\n完我! 总计: {len(all_entries)} 条 (幒净:{cc}, 混噪:{nc})")

if __name__ == "__main__":
    asyncio.run(main())
