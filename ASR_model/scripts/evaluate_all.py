import os, json, random, torch, librosa, numpy as np, tempfile, soundfile as sf
from qwen_asr import Qwen3ASRModel
from peft import PeftModel

MODEL_PATH = "/root/autodl-tmp/model-0.6b"
JSONL_PATH = "/root/autodl-tmp/data/jsonl/train.jsonl"
OUTPUT_DIR = "/root/autodl-tmp/lora_output_06b_v3"
N = 50
SNR = 10
random.seed(42)

def add_noise(wav, snr):
    n = np.random.randn(len(wav))
    sp = np.mean(wav**2)
    np_ = np.mean(n**2)
    n *= np.sqrt(sp / (10**(snr/10)) / np_)
    return wav + n

def cer(r, h):
    r, h = r.strip(), h.strip()
    if not r: return 1.0 if h else 0.0
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0]=i
    for j in range(len(h)+1): d[0][j]=j
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1):
            c = 0 if r[i-1]==h[j-1] else 1
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+c)
    return d[len(r)][len(h)]/len(r)

with open(JSONL_PATH) as f:
    data = [json.loads(l) for l in f]
used = set(random.sample(range(len(data)), 23940))
test_idx = random.sample([i for i in range(len(data)) if i not in used], N)
tests = [data[i] for i in test_idx]
refs = [d['text'].split('<asr_text>')[-1].strip() for d in tests]
print(f"训练: {len(used)}, 测试: {len(tests)}")

base = Qwen3ASRModel.from_pretrained(MODEL_PATH)
ckpts = sorted([d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint-")],
               key=lambda x: int(x.split("-")[1]))
res = []

def run(name):
    ca, na = 0, 0
    for i, d in enumerate(tests):
        w, _ = librosa.load(d['audio'], sr=16000, mono=True)
        tf = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
        sf.write(tf, w, 16000)
        r = base.transcribe(audio=tf)
        os.unlink(tf)
        p = r[0].text.strip().split('<asr_text>')[-1].strip()
        ca += cer(refs[i], p)
        nw = add_noise(w, SNR)
        tf = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
        sf.write(tf, nw, 16000)
        r = base.transcribe(audio=tf)
        os.unlink(tf)
        p = r[0].text.strip().split('<asr_text>')[-1].strip()
        na += cer(refs[i], p)
        if (i+1)%10==0: print(f"  [{i+1}/{N}]")
    ca/=N; na/=N
    print(f"  Clean={ca:.4f}  Noise={na:.4f}  Avg={(ca+na)/2:.4f}")
    res.append((name, ca, na))

print("=== Base ===")
run("Base")
for c in ckpts:
    print(f"\n=== {c} ===")
    base.model = PeftModel.from_pretrained(base.model, os.path.join(OUTPUT_DIR, c))
    run(c)
    base.model = base.model.unload()

res.sort(key=lambda x: (x[1]+x[2])/2)
print("\n"+"="*60)
print("TOP 5")
for i in range(5):
    n,c,no=res[i]
    print(f"  #{i+1}: {n:25s} Clean={c:.4f} Noisy={no:.4f} Avg={(c+no)/2:.4f}")
print("\n全部排名:")
for i,(n,c,no) in enumerate(res):
    print(f"  {i+1:2d}. {n:25s} Clean={c:.4f} Noisy={no:.4f} Avg={(c+no)/2:.4f}")
