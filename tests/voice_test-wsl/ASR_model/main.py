import os
import torch
import librosa
import numpy as np
from transformers import AutoModel, AutoProcessor

class ASREngine:
    def __init__(self, model_path, device="cpu", finetune_ckpt=None):
        self.device = device

        # 处理器：启用 trust_remote_code 和 fix_mistral_regex
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            fix_mistral_regex=True,
            local_files_only=True,
        )

        # 模型：使用 AutoModel 并启用 trust_remote_code
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        if device == "cpu":
            self.model = self.model.to("cpu")
        self.model.eval()

        # 可选加载 LoRA
        if finetune_ckpt and os.path.isdir(finetune_ckpt):
            try:
                from peft import PeftModel
                print(f"尝试加载 LoRA: {finetune_ckpt}")
                self.model = PeftModel.from_pretrained(
                    self.model,
                    finetune_ckpt,
                    strict=False,
                    ignore_mismatched_sizes=True,
                    ignore_missing_keys=True
                )
                self.model = self.model.merge_and_unload()
                if device == "cpu":
                    self.model = self.model.to("cpu")
                self.model.eval()
                print("LoRA 加载成功")
            except Exception as e:
                print(f"LoRA 加载失败（继续使用基础模型）: {e}")

    def load_audio(self, audio_path):
        wav, sr = librosa.load(audio_path, sr=16000)
        if len(wav.shape) > 1:
            wav = wav.mean(axis=1)
        return wav.astype(np.float32)

    def transcribe(self, audio_path):
        audio_np = self.load_audio(audio_path)
        inputs = self.processor(
            audio=audio_np,
            text="",
            return_tensors="pt"
        )
        input_features = inputs["input_features"].to(self.device)

        # 自动补全 mask（如果缺失）
        if "input_features_mask" not in inputs or inputs["input_features_mask"] is None:
            time_len = input_features.shape[-1]
            mask = torch.ones((input_features.shape[0], time_len), dtype=torch.long, device=self.device)
            inputs["input_features_mask"] = mask
        else:
            inputs["input_features_mask"] = inputs["input_features_mask"].to(self.device)

        # 获取 bos_token_id
        if hasattr(self.processor, 'tokenizer') and self.processor.tokenizer.bos_token_id is not None:
            bos_token_id = self.processor.tokenizer.bos_token_id
        else:
            bos_token_id = 151643  # Qwen 常用

        with torch.no_grad():
            pred_ids = self.model.generate(
                input_features=input_features,
                input_features_mask=inputs["input_features_mask"],
                max_new_tokens=200,
                bos_token_id=bos_token_id,
            )
        text = self.processor.decode(pred_ids[0], skip_special_tokens=True)
        return text
