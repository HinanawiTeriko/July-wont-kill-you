# Qwen3-ASR 驾驶指令语音识别模块

基于 Qwen3-ASR-0.6B 的 LoRA 微调实现，用于驾驶语音指令识别。
包含训练脚本、评估脚本、5 个最优 LoRA checkpoint 及推理示例。

## 环境配置

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

## 下载基模型

使用 modelscope 或 HuggingFace 下载 Qwen3-ASR-0.6B：

modelscope download --model Qwen/Qwen3-ASR-0.6B --local_dir ./Qwen3-ASR-0.6B

或 HuggingFace:
pip install -U huggingface_hub
huggingface-cli download Qwen/Qwen3-ASR-0.6B --local-dir ./Qwen3-ASR-0.6B

## 推理示例

python inference_example.py --model ./Qwen3-ASR-0.6B --checkpoint ./checkpoints/checkpoint-7200 --audio test.wav

对比全部 checkpoint:
python inference_example.py --model ./Qwen3-ASR-0.6B --audio test.wav --compare --checkpoint_dir ./checkpoints

## Checkpoints

微调数据：AISHELL-5 真实人声 23940 条 + 驾驶 TTS 7980 条（3:1）。
评估：50 条 AISHELL-5 音频，干净 + SNR 10dB 噪音，按平均 CER 排序选 TOP5。

| Checkpoint | Clean CER | Noisy CER | Avg |
|------------|-----------|-----------|-----|
| checkpoint-7200 | 0.1677 | 0.2488 | 0.2083 |
| checkpoint-2000 | 0.1799 | 0.2401 | 0.2100 |
| checkpoint-5600 | 0.1718 | 0.2536 | 0.2127 |
| checkpoint-3200 | 0.1923 | 0.2338 | 0.2131 |
| checkpoint-1600 | 0.1766 | 0.2514 | 0.2140 |

基模型未微调时 Avg CER 为 0.2807。

## 训练

训练脚本见 scripts/run_lora_sft.py，数据准备脚本见 scripts/prepare_aishell5.py。