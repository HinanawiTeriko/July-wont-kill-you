#!/usr/bin/env python3
"""
Qwen3-ASR LoRA 微调脚本（基于官方 qwen3_asr_sft.py 修改）
支持 LoRA / 全量微调 / SpecAugment
"""
import argparse
import os
import re
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import librosa
import torch
from datasets import load_dataset
from qwen_asr import Qwen3ASRModel
from transformers import (GenerationConfig, Trainer, TrainerCallback,
                          TrainingArguments)

try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    print("[警告] peft 未安装，LoRA 模式不可用。运行: pip install peft")


def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return
    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError("Cannot patch forward: model has no `.thinker.forward`.")
    def forward(self, input_ids=None, attention_mask=None, input_features=None,
                feature_attention_mask=None, labels=None, **kwargs):
        return self.thinker.forward(
            input_ids=input_ids, attention_mask=attention_mask,
            input_features=input_features, feature_attention_mask=feature_attention_mask,
            labels=labels, **kwargs)
    cls.forward = forward
    cls._forward_patched = True


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_checkpoint(output_dir):
    if not output_dir or not os.path.isdir(output_dir):
        return None
    best_step, best_path = None, None
    for name in os.listdir(output_dir):
        m = _CKPT_RE.match(name)
        if not m:
            continue
        step = int(m.group(1))
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and (best_step is None or step > best_step):
            best_step = step
            best_path = path
    return best_path


def load_audio(path, sr=16000):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav


def make_preprocess_fn_prefix_only(processor):
    def _preprocess(ex):
        prompt = ex.get("prompt", "")
        prefix_msgs = [
            {"role": "system", "content": prompt or ""},
            {"role": "user", "content": [{"type": "audio", "audio": None}]},
        ]
        prefix_text = processor.apply_chat_template(
            [prefix_msgs], add_generation_prompt=True, tokenize=False)[0]
        return {"prompt": prompt, "audio": ex["audio"],
                "target": ex["text"], "prefix_text": prefix_text}
    return _preprocess


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000
    use_specaugment: bool = False
    specaug_freq_mask: int = 8
    specaug_time_mask: int = 8
    specaug_num_masks: int = 2

    def _apply_specaugment(self, input_features):
        """SpecAugment: 随机遮挡频率/时间区域，兼容 3D 和 4D 输入"""
        if not self.use_specaugment or input_features is None:
            return input_features
        feats = input_features.clone()
        if feats.dim() == 4:
            bsz, _, n_mels, n_frames = feats.shape
            for _ in range(self.specaug_num_masks):
                f = int(torch.randint(1, max(2, self.specaug_freq_mask + 1), (1,)).item())
                f0 = int(torch.randint(0, max(1, n_mels - f), (1,)).item())
                feats[:, :, f0:f0+f, :] = 0
                t = int(torch.randint(1, max(2, self.specaug_time_mask + 1), (1,)).item())
                t0 = int(torch.randint(0, max(1, n_frames - t), (1,)).item())
                feats[:, :, :, t0:t0+t] = 0
        else:
            bsz, n_mels, n_frames = feats.shape
            for _ in range(self.specaug_num_masks):
                f = int(torch.randint(1, max(2, self.specaug_freq_mask + 1), (1,)).item())
                f0 = int(torch.randint(0, max(1, n_mels - f), (1,)).item())
                feats[:, f0:f0+f, :] = 0
                t = int(torch.randint(1, max(2, self.specaug_time_mask + 1), (1,)).item())
                t0 = int(torch.randint(0, max(1, n_frames - t), (1,)).item())
                feats[:, :, t0:t0+t] = 0
        return feats

    def __call__(self, features):
        audio_paths = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]
        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]
        audios = [load_audio(p, sr=self.sampling_rate) for p in audio_paths]
        fi = self.processor(
            text=full_texts, audio=audios, return_tensors="pt",
            padding=True, truncation=False)
        pi = self.processor(
            text=prefix_texts, audio=audios, return_tensors="pt",
            padding=True, truncation=False)
        # SpecAugment
        if "input_features" in fi and self.use_specaugment:
            fi["input_features"] = self._apply_specaugment(fi["input_features"])
        pl = pi["attention_mask"].sum(dim=1).tolist()
        labels = fi["input_ids"].clone()
        for i, l in enumerate(pl):
            labels[i, :l] = -100
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        fi["labels"] = labels
        return fi


class CastFloatInputsTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=model_dtype)
        return inputs


def copy_required_hf_files(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    required = ["config.json", "generation_config.json", "preprocessor_config.json",
                "processor_config.json", "tokenizer_config.json", "tokenizer.json",
                "special_tokens_map.json", "chat_template.json", "merges.txt", "vocab.json"]
    for fn in required:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, fn))


class MakeEveryCheckpointInferableCallback(TrainerCallback):
    def __init__(self, base_model_path):
        self.base_model_path = base_model_path

    def on_save(self, args, state, control, **kwargs):
        if args.process_index != 0:
            return control
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            ckpt_dir = kwargs.get("checkpoint", ckpt_dir)
        copy_required_hf_files(self.base_model_path, ckpt_dir)
        return control


def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR LoRA Finetuning")

    p.add_argument("--model_path", type=str, default="Qwen/Qwen3-ASR-1.7B")
    p.add_argument("--train_file", type=str, default="train.jsonl")
    p.add_argument("--eval_file", type=str, default="")
    p.add_argument("--output_dir", type=str, default="./qwen3-asr-lora-out")

    p.add_argument("--use_lora", type=int, default=1)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_target_modules", type=str, default="q_proj,v_proj,k_proj,o_proj")

    p.add_argument("--sr", type=int, default=16000)

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_acc", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--warmup_ratio", type=float, default=0.05)

    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--pin_memory", type=int, default=1)
    p.add_argument("--persistent_workers", type=int, default=1)
    p.add_argument("--prefetch_factor", type=int, default=2)

    # SpecAugment
    p.add_argument("--use_specaugment", type=int, default=0)
    p.add_argument("--specaug_freq_mask", type=int, default=8)
    p.add_argument("--specaug_time_mask", type=int, default=8)
    p.add_argument("--specaug_num_masks", type=int, default=2)

    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=3)

    p.add_argument("--resume_from", type=str, default="")
    p.add_argument("--resume", type=int, default=0)

    return p.parse_args()


def main():
    args_cli = parse_args()
    if not args_cli.train_file:
        raise ValueError("TRAIN_FILE is required")

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

    print(f"[1/5] 加载基础模型: {args_cli.model_path}")
    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args_cli.model_path, dtype=torch.bfloat16 if use_bf16 else torch.float16, device_map=None)
    model = asr_wrapper.model
    processor = asr_wrapper.processor
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)

    if args_cli.use_lora and HAS_PEFT:
        print(f"[2/5] 应用 LoRA (r={args_cli.lora_r})...")
        target_modules = [m.strip() for m in args_cli.lora_target_modules.split(",")]
        lora_config = LoraConfig(
            r=args_cli.lora_r, lora_alpha=args_cli.lora_alpha,
            lora_dropout=args_cli.lora_dropout, target_modules=target_modules,
            bias="none", task_type=TaskType.CAUSAL_LM)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    elif args_cli.use_lora and not HAS_PEFT:
        print("[错误] use_lora=1 但 peft 未安装")
        return
    else:
        print("[2/5] 全量微调模式")

    print(f"[3/5] 加载数据: {args_cli.train_file}")
    raw_ds = load_dataset("json", data_files={
        "train": args_cli.train_file,
        **({"validation": args_cli.eval_file} if args_cli.eval_file else {}),
    })
    ds = raw_ds.map(make_preprocess_fn_prefix_only(processor), num_proc=1)
    keep = {"prompt", "audio", "target", "prefix_text"}
    for split in ds.keys():
        drop = [c for c in ds[split].column_names if c not in keep]
        if drop:
            ds[split] = ds[split].remove_columns(drop)

    collator = DataCollatorForQwen3ASRFinetuning(processor=processor, sampling_rate=args_cli.sr)
    collator.use_specaugment = bool(args_cli.use_specaugment)
    collator.specaug_freq_mask = args_cli.specaug_freq_mask
    collator.specaug_time_mask = args_cli.specaug_time_mask
    collator.specaug_num_masks = args_cli.specaug_num_masks

    print(f"[4/5] 配置训练参数...")
    training_args = TrainingArguments(
        output_dir=args_cli.output_dir,
        per_device_train_batch_size=args_cli.batch_size,
        gradient_accumulation_steps=args_cli.grad_acc,
        learning_rate=args_cli.lr,
        num_train_epochs=args_cli.epochs,
        logging_steps=args_cli.log_steps,
        lr_scheduler_type=args_cli.lr_scheduler_type,
        warmup_ratio=args_cli.warmup_ratio,
        dataloader_num_workers=args_cli.num_workers,
        dataloader_pin_memory=(args_cli.pin_memory == 1),
        dataloader_persistent_workers=(args_cli.persistent_workers == 1),
        dataloader_prefetch_factor=args_cli.prefetch_factor if args_cli.num_workers > 0 else None,
        save_strategy=args_cli.save_strategy,
        save_steps=args_cli.save_steps,
        save_total_limit=args_cli.save_total_limit,
        save_safetensors=True,
        eval_strategy="steps" if args_cli.eval_file else "no",
        eval_steps=args_cli.save_steps,
        do_eval=bool(args_cli.eval_file),
        bf16=use_bf16,
        fp16=not use_bf16,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = CastFloatInputsTrainer(
        model=model, args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation", None),
        data_collator=collator,
        tokenizer=processor.tokenizer,
        callbacks=[MakeEveryCheckpointInferableCallback(base_model_path=args_cli.model_path)],
    )

    print(f"[5/5] 开始训练！")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    可训练参数: {trainable:,}")

    resume_from = (args_cli.resume_from or "").strip()
    if not resume_from and args_cli.resume == 1:
        resume_from = find_latest_checkpoint(training_args.output_dir) or ""
    if resume_from:
        print(f"    断点续训: {resume_from}")
        trainer.train(resume_from_checkpoint=resume_from)
    else:
        trainer.train()

    print(f"训练完成！checkpoint 保存在: {args_cli.output_dir}")


if __name__ == "__main__":
    main()
