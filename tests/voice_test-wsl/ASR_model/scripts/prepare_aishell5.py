
"""AISHELL-5 -> Qwen3-ASR JSONL (librosa版, 比ffmpeg快10x)"""
import argparse, glob, json, os, re, sys
import librosa
import soundfile as sf

def parse_textgrid(tg_path):
    segs = []
    xmin = xmax = 0.0
    text = ""
    with open(tg_path,"r",encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("xmin ="): xmin = float(s.split("=")[1].strip())
            elif s.startswith("xmax ="): xmax = float(s.split("=")[1].strip())
            elif s.startswith("text ="):
                m = re.search(r'text\s*=\s*"([^"]*)"', s)
                text = m.group(1).strip() if m else ""
                if text and text.lower() not in ("sil","silence","","sp"):
                    segs.append({"start":xmin,"end":xmax,"text":text})
    return segs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", default="/root/autodl-tmp/data/jsonl")
    p.add_argument("--segments_dir", default="/root/autodl-tmp/data/aishell5_segments")
    p.add_argument("--use_near", action="store_true", default=True)
    p.add_argument("--use_far", action="store_true", default=False)
    p.add_argument("--dev_ratio", type=float, default=0.1)
    p.add_argument("--max_sessions", type=int, default=0)
    args = p.parse_args()
    
    os.makedirs(args.segments_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    
    sessions = sorted([d for d in glob.glob(os.path.join(args.data_dir,"*")) if os.path.isdir(d)])
    if args.max_sessions > 0: sessions = sessions[:args.max_sessions]
    print(f"[1] 找到 {len(sessions)} 个会话")
    
    dev_ids = set(os.path.basename(d) for d in sessions[:int(len(sessions)*args.dev_ratio)])
    entries = {"train":[], "dev":[]}
    sid = 0
    
    for idx, sdir in enumerate(sessions):
        sname = os.path.basename(sdir)
        split = "dev" if sname in dev_ids else "train"
        
        # 提前加载所有 WAV 到缓存（避免反复读盘）
        wav_cache = {}
        for tg in glob.glob(os.path.join(sdir,"*.TextGrid")) + glob.glob(os.path.join(sdir,"*.textgrid")):
            base = os.path.splitext(os.path.basename(tg))[0]
            if base.upper().startswith("DA") and not args.use_near: continue
            if base.upper().startswith("DX") and not args.use_far: continue
            if not base.upper().startswith("DA") and not base.upper().startswith("DX"): continue
            
            wav_path = os.path.join(sdir, base + ".wav")
            if not os.path.exists(wav_path): continue
            
            # 加载音频到内存
            if wav_path not in wav_cache:
                try:
                    audio, sr = librosa.load(wav_path, sr=16000, mono=True)
                    wav_cache[wav_path] = (audio, sr)
                except:
                    continue
            
            audio, sr = wav_cache[wav_path]
            segs = parse_textgrid(tg)
            if not segs: continue
            
            for seg in segs:
                seg_path = os.path.join(args.segments_dir, f"{sname}_{base}_{sid:06d}.wav")
                sid += 1
                start_sample = int(seg["start"] * sr)
                end_sample = int(seg["end"] * sr)
                if end_sample - start_sample < 160: continue  # 跳过 <10ms 的片段
                seg_audio = audio[start_sample:end_sample]
                try:
                    sf.write(seg_path, seg_audio, sr)
                except:
                    continue
                
                text = re.sub(r'\s+',"", seg["text"].strip())
                if not text: continue
                entries[split].append({"audio":seg_path, "text":f"language Chinese<asr_text>{text}"})
        
        if (idx+1) % 20 == 0:
            print(f"  进度 {idx+1}/{len(sessions)} 会话, 已生成 {len(entries['train'])+len(entries['dev'])} 条")
    
    for name, data in entries.items():
        if not data: continue
        out = os.path.join(args.output_dir, f"{name}.jsonl")
        with open(out,"w",encoding="utf-8") as f:
            for e in data: f.write(json.dumps(e,ensure_ascii=False) + "\n")
        print(f"[2] {name}: {len(data)} 条 -> {out}")
    total = len(entries['train'])+len(entries['dev'])
    print(f"[3] 总计 {total} 条, 训练 {len(entries['train'])} 条, 验证 {len(entries['dev'])} 条")

if __name__ == "__main__":
    main()
