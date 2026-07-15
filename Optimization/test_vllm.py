"""
vLLM 部署测试 — Qwen3-ASR-0.6B (bf16)
初步在vllm上跑通Qwen3-ASR-0.6B
开始前请确保使用指令pip install -U qwen-asr[vllm]导入依赖，其他版本可能并不支持

对比两种模式:
  A. 默认 (含 CUDA Graph 加速)
  启动B取消注释部分即可
  B. enforce_eager (跳过 CUDA Graph)
"""

import time
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parent / ""#模型存放地址
TEST_AUDIO = Path(__file__).resolve().parent / ""#测试数据地址

KWARGS_BASE = dict(          #加载参数
    model=str(MODEL_DIR),
    gpu_memory_utilization=0.7,
    max_model_len=2048,
    max_num_seqs=1,
    max_new_tokens=256,
)


def test_vllm(enforce_eager: bool = False) -> tuple[str, float]:
    """使用 vLLM 后端推理, 返回 (text, latency_ms)"""

    from qwen_asr import Qwen3ASRModel

    kwargs = {**KWARGS_BASE}
    if enforce_eager:
        kwargs["enforce_eager"] = True

    model = Qwen3ASRModel.LLM(**kwargs)

    # 预热 (丢弃 CUDA Graph 捕获时间)
    # 如果没有预热阶段，第一次启动推理会花费很长时间
    model.transcribe(audio=str(TEST_AUDIO), language="Chinese")
    torch.cuda.synchronize()

    # 正式测量
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    results = model.transcribe(audio=str(TEST_AUDIO), language="Chinese")
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    return results[0].text, (t1 - t0) * 1000


def main():
    print("=" * 60)
    print("vLLM bf16 推理延迟测试 — Qwen3-ASR-0.6B")
    print(f"  模型: {MODEL_DIR}")
    print(f"  音频: {TEST_AUDIO}")
    print("=" * 60)

    results = {}

    # 模式 A: 默认 (含 CUDA Graph)
    print("\n" + "-" * 40)
    print("模式 A: 默认 (with CUDA Graph)")
    print("-" * 40)
    text_a, lat_a = test_vllm(enforce_eager=False)
    results["default"] = (text_a, lat_a)
    print(f"  转录: {text_a}")
    print(f"  延迟: {lat_a:.2f} ms")

#     # 模式 B: enforce_eager
#     print("\n" + "-" * 40)
#     print("模式 B: enforce_eager (跳过 CUDA Graph)")
#     print("-" * 40)
#     text_b, lat_b = test_vllm(enforce_eager=True)
#     results["eager"] = (text_b, lat_b)
#     print(f"  转录: {text_b}")
#     print(f"  延迟: {lat_b:.2f} ms")

#     # 对比
#     print("\n" + "=" * 60)
#     print("结果对比")
#     print("=" * 60)

#     match = text_a == text_b
#     speedup = results["eager"][1] / results["default"][1]

#     print(f"""
#   ┌──────────────────┬──────────────┬──────────┐
#   │ 模式              │ 延迟 (ms)     │ 加速比    │
#   ├──────────────────┼──────────────┼──────────┤
#   │ 默认 (CUDA Graph) │ {results['default'][1]:>10.2f} │    1.00x │
#   │ enforce_eager     │ {results['eager'][1]:>10.2f} │ {speedup:>7.2f}x │
#   ├──────────────────┴──────────────┴──────────┤
#   │ 转录一致: {'✅' if match else '❌'}                      │
#   │ CUDA Graph 收益: {'{:.1f}%'.format((speedup - 1) * 100) + ' 加速' if speedup < 1 else '{:.1f}% 减速'.format((speedup - 1) * 100)}│
#   └───────────────────────────────────────────┘
# """)

#     best = min(results.values(), key=lambda x: x[1])
#     best_lat = best[1]
#     if best_lat < 50:
#         print(f"🎯 最佳延迟 {best_lat:.2f}ms ≤ 50ms 目标 ✅")
#     else:
#         print(f"⚠️  最佳延迟 {best_lat:.2f}ms > 50ms 目标, 超出 {(best_lat - 50):.0f}ms")

#     print(f"\n  备注: 预热推理不计入延迟, 只统计第二轮结果。")


if __name__ == "__main__":
    main()
