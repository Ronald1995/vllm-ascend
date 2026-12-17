# Cross-Vendor Zero-Mismatch RL on Ascend 950DT (DeepSeek-V4.1-Flash-1017)

Canonical Scheme-1 cross-architecture operators (`dsv41_xarch_ops.py`), full 40-layer DeepSeek-V4.1-Flash-1017 backbone (`dsv41_xarch_model.py`), and standalone pure-PyTorch NPU full-40-layer GRPO LoRA trainer (`dsv41_950_trainer.py`, `dsv41_950_pytorch_trainer_daemon.py`) achieving bitwise-identical (`0` bit diffs) train-inference log-probabilities between `4x NVIDIA H20-3e` (`vLLM 0.31.0` rollout) and `8x Huawei Ascend 950DT` (`torch 2.10.0 + torch_npu 2.10.0.post7`, **zero `vLLM` / `vLLM-Ascend` runtime on the training side**).

## Key Design

- **Zero `vLLM-Ascend` on the training side**: `dsv41_950_pytorch_trainer_daemon.py` runs directly on PyTorch + `torch_npu`. A single 40-layer canonical forward pass produces training log-probabilities directly audited against H20 `vLLM` rollout log-probabilities (`train_vs_rollout_bit_diffs == 0`), avoiding any inference server on the training cluster.
- **All 40 layers LoRA (`layers 0..39`, 160 pairs, `4,935,680` FP32 params)**: `DSV41Full40LayerGRPOTrainer` checkpoints per-layer `(h_in, pre_mix_in)` on CPU RAM and runs explicit single-NPU sequential reverse-order backward (`Layer 39 -> Layer 0`) with `torch.npu.set_device(layer.device)` and per-device FP32 `AdamW`, eliminating cross-NPU autograd deadlocks.

## Verified Hardware Results (2-Step GSM8K GRPO, `B=16`, `max_new_tokens=2048`, All 40 Layers LoRA)

| Step | Verified Tokens | `train_vs_rollout_bit_diffs` | `logp_max_abs_diff` | `ppo_kl` (Schulman) | `ratio_max_err` | Active LoRA Layers | `grad_norm` | `lora_B_l2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 0 (initial LoRA) | 1,540 | **0** | **0.0** | **0.0** | **0.0** | **40 / 40** | 0.032057 | 0.159532 |
| Step 1 (post 40L sync) | 1,926 | **0** | **0.0** | **0.0** | **0.0** | **40 / 40** | 0.038114 | 0.246715 |
| **Total (32 responses)** | **3,466** | **0 / 3,466** | **0.0** | **0.0** | **0.0** | **40 / 40** | — | — |

## CPU Unit Tests

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_xarch_dsv41_ops.py
```
