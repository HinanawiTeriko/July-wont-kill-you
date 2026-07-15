# ========================================
# ASR Model — 依赖清单
# 按使用场景分组
# ========================================

# ---- 通用 ----
torch>=2.4.0
transformers>=4.57.0
modelscope

# ---- 微调 & 推理 (transformers 后端) ----
qwen-asr>=0.0.6
flash-attn

# ---- 部署 (vLLM 后端) ----
vllm>=0.25
qwen-asr[vllm]

# ---- 后训练量化可行性验证 (torchao, 可选) ----
torchao

# ---- 精度验证 ----
jiwer
