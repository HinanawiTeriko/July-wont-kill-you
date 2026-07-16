import json, os, re, torch
from qwen_asr import Qwen3ASRModel
from peft import PeftModel

def cer(ref, hyp):
    ref = re.sub(r'\s+', '', ref)
    hyp = re.sub(r'\s+', '', hyp)
    if not ref: return 1.0
    m, n = len(ref), len(hyp)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): dp[i][0] = i
    for j in range(n+1): dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1] + (0 if ref[i-1]==hyp[j-1] else 1))
    return dp[m][n] / max(m, 1)

def extract_text(tg_path):
    text = ""
    with open(tg_path, "r") as f:
        for line in f:
            m = re.search(r'text\s*=\s*"([^"]*)"', line.strip())
            if m:
                t = m.group(1).strip()
                if t and t.lower() not in ("sil","silence","","sp"):
                    text += t
    return text

# 收集测试数据
test_data = []
eval_dir = "/root/autodl-tmp/data/Eval1"
for sdir in sorted(os.listdir(eval_dir)):
    sdir = os.path.join(eval_dir, sdir)
    if not os.path.isdir(sdir): continue
    for f in os.listdir(sdir):
        if f.endswith(".TextGrid") and f.startswith("DA"):
            base = f.replace(".TextGrid","")
            wav = os.path.join(sdir, base+".wav")
            tg = os.path.join(sdir, f)
            if not os.path.exists(wav): continue
            text = extract_text(tg)
            if text:
                test_data.append((wav, text))

print(f"测试数据: {len(test_data)} 条")
for w, t in test_data:
    print(f"  {os.path.basename(w)} -> {t[:40]}...")

base_model_path = "/root/autodl-tmp/model-1.7b"
output_dir = "/root/autodl-tmp/lora_output"

# 测每个 checkpoint
results = []
for ckpt_dir in sorted(os.listdir(output_dir)):
    if not ckpt_dir.startswith("checkpoint-"): continue
    ckpt_path = os.path.join(output_dir, ckpt_dir)
    if not os.path.isdir(ckpt_path): continue
    
    print(f"\n=== {ckpt_dir} ===")
    base = Qwen3ASRModel.from_pretrained(base_model_path, dtype=torch.bfloat16, device_map="cuda:0")
    base.model = PeftModel.from_pretrained(base.model, ckpt_path)
    total_cer = 0
    for wav_path, ref_text in test_data:
        result = base.transcribe(audio=wav_path, language="Chinese")
        hyp = result[0].text if result else ""
        c = cer(ref_text, hyp)
        total_cer += c
        print(f"  ref=[{ref_text[:30]}] pred=[{hyp[:30]}] CER={c:.3f}")
    avg_cer = total_cer / len(test_data)
    acc = (1 - avg_cer) * 100
    results.append((avg_cer, acc, ckpt_dir))
    print(f"  >> CER={avg_cer:.4f}  ACC={acc:.2f}%")
    del base
    torch.cuda.empty_cache()

print("\n\n========== 最终排名 ==========")
results.sort(key=lambda x: x[0])
for i, (cer_val, acc, name) in enumerate(results):
    print(f"  {i+1}. {name}: CER={cer_val:.4f}  ACC={acc:.2f}%")
print(f"\n最佳: {results[0][2]} (ACC={results[0][1]:.2f}%)")
