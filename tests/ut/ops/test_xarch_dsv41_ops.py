"""CPU unit tests for cross-architecture 0-bit-diff DeepSeek-V4.1 operators."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import torch

_OPS_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "xarch_zero_mismatch"
    / "dsv41_xarch_ops.py"
)
_SPEC = importlib.util.spec_from_file_location("dsv41_xarch_ops", _OPS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
xo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(xo)


def _u32_bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().to(torch.float32).view(torch.int32)


class TestXArchDSV41Ops(unittest.TestCase):
    """Verify exact numerical contracts of canonical cross-arch operators on CPU."""

    def test_zero_sfu_primitives_accuracy(self) -> None:
        x_pos = torch.tensor([0.125, 0.5, 1.0, 2.75, 16.5], dtype=torch.float32)
        self.assertLess((xo.rcp_pos_rn(x_pos) - (1.0 / x_pos)).abs().max().item(), 1e-6)
        self.assertLess((xo.rsqrt_pos_rn(x_pos) - torch.rsqrt(x_pos)).abs().max().item(), 1e-6)
        self.assertLess((xo.sqrt_pos_rn(x_pos) - torch.sqrt(x_pos)).abs().max().item(), 1e-6)
        self.assertLess((xo.log_rn(x_pos) - torch.log(x_pos)).abs().max().item(), 2e-6)

        x = torch.tensor([-12.0, -1.5, 0.0, 1.5, 12.0], dtype=torch.float32)
        exp_ref = torch.exp(x)
        self.assertLess(((xo.exp_rn(x) - exp_ref).abs() / exp_ref).max().item(), 1e-5)
        self.assertLess((xo.sigmoid_rn(x) - torch.sigmoid(x)).abs().max().item(), 1e-6)
        self.assertLess((xo.softplus_rn(x) - torch.nn.functional.softplus(x)).abs().max().item(), 1e-5)

        logits = torch.tensor([[1.2, -0.5, 3.4, 0.0, -2.1]], dtype=torch.float32)
        lp_x = xo.log_softmax_xarch(logits)
        lp_ref = torch.log_softmax(logits, dim=-1)
        self.assertLess((lp_x - lp_ref).abs().max().item(), 1e-5)

    def test_ozaki_packed_and_batch_invariance(self) -> None:
        g = torch.Generator().manual_seed(7)
        a = torch.randn((6, 64), generator=g, dtype=torch.float32).to(torch.bfloat16)
        w = torch.randn((48, 64), generator=g, dtype=torch.float32).to(torch.bfloat16)

        y_ref = xo.ozaki_matmul_bf16(a, w, out_dtype=torch.float32)
        packed = xo.ozaki_pack_weight_chunked(w, max_n_chunk=32)
        y_pack = xo.ozaki_matmul_packed(a, packed, out_dtype=torch.float32)
        self.assertTrue(torch.equal(_u32_bits(y_ref), _u32_bits(y_pack)))

        # Row independence (batch-size invariance: B=6 vs B=1)
        y_single = xo.ozaki_matmul_packed(a[3:4], packed, out_dtype=torch.float32)
        self.assertTrue(torch.equal(_u32_bits(y_pack[3:4]), _u32_bits(y_single)))

    def test_fused_fp4_gate_up_exact(self) -> None:
        g = torch.Generator().manual_seed(13)
        x = torch.randn((4, 64), generator=g, dtype=torch.float32).to(torch.bfloat16)
        w1_u8 = torch.randint(0, 255, (32, 32), generator=g, dtype=torch.uint8)
        w1_s = torch.randint(120, 126, (32, 2), generator=g, dtype=torch.uint8)
        w3_u8 = torch.randint(0, 255, (32, 32), generator=g, dtype=torch.uint8)
        w3_s = torch.randint(120, 126, (32, 2), generator=g, dtype=torch.uint8)

        g_sep = xo.linear_fp4_xarch(x, w1_u8, w1_s, out_dtype=torch.float32)
        u_sep = xo.linear_fp4_xarch(x, w3_u8, w3_s, out_dtype=torch.float32)
        g_fus, u_fus = xo.linear_fp4_gate_up_xarch(x, w1_u8, w1_s, w3_u8, w3_s, out_dtype=torch.float32)
        self.assertTrue(torch.equal(_u32_bits(g_sep), _u32_bits(g_fus)))
        self.assertTrue(torch.equal(_u32_bits(u_sep), _u32_bits(u_fus)))

    def test_sparse_attn_prefill_equals_decode_bitwise(self) -> None:
        g = torch.Generator().manual_seed(29)
        s_len, n_heads, head_dim = 12, 4, 32
        q = torch.randn((1, s_len, n_heads, head_dim), generator=g).to(torch.bfloat16)
        kv = torch.randn((1, s_len, head_dim), generator=g).to(torch.bfloat16)
        sink = torch.linspace(-1.0, 1.0, n_heads, dtype=torch.float32)
        idxs = torch.full((1, s_len, s_len), -1, dtype=torch.int32)
        for t in range(s_len):
            idxs[0, t, : t + 1] = torch.arange(0, t + 1, dtype=torch.int32)

        o_prefill = xo.sparse_attn_xarch(q, kv, sink, idxs, head_dim**-0.5, chunk_t=4)
        for t in (0, 5, s_len - 1):
            o_dec = xo.sparse_attn_xarch(
                q[:, t : t + 1], kv, sink, idxs[:, t : t + 1], head_dim**-0.5, chunk_t=4
            )
            self.assertTrue(
                torch.equal(o_prefill[0, t].view(torch.uint16), o_dec[0, 0].view(torch.uint16)),
                f"Prefill != Decode bit mismatch at t={t}",
            )


if __name__ == "__main__":
    unittest.main()
