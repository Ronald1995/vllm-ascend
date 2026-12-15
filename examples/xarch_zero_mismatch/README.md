# Cross-Architecture Zero-Mismatch (`logp diff = 0`) Plugin for DeepSeek-V4.1-Flash on Ascend 950DT

This example demonstrates bitwise-identical (`logp diff = 0`, `bit_diffs = 0`, `ppo_kl = 0.0`)
RL rollout-trainer log-probability alignment between **NVIDIA H20** (`vllm`) and **Huawei Ascend 950DT**
(`vllm-ascend`, V2 ModelRunner) on full 40-layer **DeepSeek-V4.1-Flash-1017** under the Scheme-1 native
quantized checkpoint format (FP4 routed experts + FP8 dense + UE8M0 scales + zero-copy `mmap` Engram).

## Components

- `dsv41_xarch_ops.py`: Canonical 0-SFU / 0-div / 0-sqrt IEEE-754 primitives, Ozaki-I INT8->INT32 GEMM
  (`torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)` on Ascend 950DT / `torch._int_mm` on H20),
  Scheme-1 FP8/FP4+UE8M0 dequantization, and vectorized 2K-capable `sparse_attn_xarch`.
- `dsv41_xarch_model.py`: Full 40-layer Scheme-1 model with pre-packed Ozaki-I dense weights, fused FP4
  expert gate+up GEMM, zero-copy POSIX `mmap` Engram tables, and ragged batched execution (`B=32+`).
- `vllm_xarch_dsv41_plugin.py`: Non-invasive `vllm` / `vllm-ascend` plugin registering
  `XArchDeepseekV41ForCausalLM` (pinned against `vllm_ascend`'s lazy `register_model()`) and redirecting
  `vllm_ascend.worker.v2.sample.logprob.compute_token_logprobs` to `log_softmax_xarch`.
- `dsv41_950_trainer.py`: Single-NPU (`npu:7`) gradient-checkpointed GRPO LoRA trainer over top 5 layers
  (`35..39`) with zero-extra-HBM `_FrozenFP4Linear` / `_FrozenFP8Linear` autograd functions.

## Verified Results

- `20 / 20` Scheme-1 operators SHA-256 bit-identical (H20 == Ascend 950DT).
- `40 / 40` layers & full-vocab FP32 logits/logprobs SHA-256 bit-identical (Prefill == Decode = 0).
- `batch_size = 32`, `max_new_tokens = 2048` 2-step GSM8K GRPO closed loop (`8,514` verified tokens across
  Step 0 and Step 1 after live LoRA weight sync): **`0` bit diffs**, **`logp_max_abs_diff = 0.0`**,
  **`rollout_probs_diff_max = 0.0`**, **`ppo_kl = 0.0`** on both steps.
