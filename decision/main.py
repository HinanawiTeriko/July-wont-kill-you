import torch

from modelscope import snapshot_download

snapshot_download(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    local_dir="decision/models/Qwen2.5-VL-3B"
)