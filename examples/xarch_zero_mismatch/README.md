# Cross-Architecture Zero-Mismatch DeepSeek-V4.1-Flash Plugin for vLLM-Ascend

Non-invasive `vllm-ascend` V2 ModelRunner plugin and Canonical-Forward / Native-BF16-Backward GRPO LoRA trainer achieving exact bitwise log-probability identity (`bit_diffs = 0`, `logp_max_abs_diff = 0.0`, `train_pre_update_ratio_max_abs_err = 0.0`) across NVIDIA H20-3e (`vllm`) and Huawei Ascend 950DT (`vllm-ascend`).

## Architecture

- **`dsv41_xarch_ops.py`**: Scheme-1 canonical primitives (3-slice Ozaki-I via exact `INT8 x INT8 -> INT32`, 0-SFU nonlinear ops, fixed pairwise reduction trees, vectorized `sparse_attn_xarch`).
- **`dsv41_xarch_model.py`**: 40-layer DeepSeek-V4.1-Flash-1017 model keeping FP4 routed experts, FP8 dense weights, UE8M0 scales, and POSIX `mmap` Engram tables packed, with full Layer-34 shared-state capture (`h`, `pre_mix`, `compress_kv`, `topk_idxs_raw`, `index_k`, `candidates`).
- **`vllm_xarch_dsv41_plugin.py`**: Registers `XArchDeepseekV41ForCausalLM` in `ModelRegistry` and hooks both V1 (`Sampler.compute_logprobs`) and V2 (`vllm_ascend.worker.v2.sample.logprob.compute_token_logprobs`).
- **`dsv41_950_trainer.py`**: Canonical-Forward / Native-BF16-Backward GRPO LoRA trainer (`_CanonicalLayerAutograd` + `_CanonicalHeadLogprobAutograd`) over layers `35..39` (20 LoRA pairs, `r=4`, `alpha=16`, `616,960` params, FP32 AdamW). Ensures `new_lp_before_step == rollout_lp == verify_lp` bit-for-bit (`ratio == 1.0`, `clip_frac == 0.0`) before every optimizer step.
- **`dsv41_950_vllm_trainer_daemon.py`**: Ascend 950DT verification & training daemon with nonnegative Schulman `ppo_kl`.

## Verified Results (4x H20-3e vLLM <-> 8x Ascend 950DT vLLM-Ascend)

- Gate 1: `20/20` Scheme-1 operators SHA-256 bit-identical.
- Gate 2: `40/40` layers + full-vocab FP32 logits/logprobs SHA-256 bit-identical; `0` Prefill vs. Decode mismatches.
- Gate 4 (`B = 32`, `max_new_tokens = 2048`, 2 GSM8K GRPO steps, `8,415` verified tokens):
  - Step 0 (`3,325` tokens): `verify_bit_diffs = 0`, `train_vs_rollout_bit_diffs = 0`, `train_vs_verify_bit_diffs = 0`, `train_pre_update_ratio_max_abs_err = 0.0`, `ppo_kl = 0.0`, `grad_norm = 0.008615`, `lora_B_l2 = 0.056461`.
  - Step 1 (`5,090` tokens, post live LoRA weight sync `943da167... -> b237210a... -> b0d60555...`): `verify_bit_diffs = 0`, `train_vs_rollout_bit_diffs = 0`, `train_vs_verify_bit_diffs = 0`, `train_pre_update_ratio_max_abs_err = 0.0`, `ppo_kl = 0.0`, `grad_norm = 0.007781`, `lora_B_l2 = 0.087811`.

## CPU Unit Tests

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_xarch_dsv41_ops.py
```
