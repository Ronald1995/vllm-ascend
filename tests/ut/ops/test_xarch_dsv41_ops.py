"""CPU unit tests for cross-architecture 0-bit-diff DeepSeek-V4.1 operators."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

_OPS_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "xarch_zero_mismatch"
    / "dsv41_xarch_ops.py"
)
if str(_OPS_PATH.parent) not in sys.path:
    sys.path.insert(0, str(_OPS_PATH.parent))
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




class TestCanonicalTrainerAutograd(unittest.TestCase):
    """CPU unit tests for Canonical-Forward / Native-BF16-Backward GRPO trainer autograd."""

    def test_canonical_head_logprob_exact_forward_and_backward(self) -> None:
        from types import SimpleNamespace
        import struct
        import torch.nn.functional as F
        from dsv41_xarch_model import XArchLayer
        from dsv41_950_trainer import _CanonicalHeadLogprobAutograd

        def _u32(val: float) -> int:
            return struct.unpack("<I", struct.pack("<f", float(val)))[0]

        torch.manual_seed(7)
        t_len, hc_mult, dim, vocab = 6, 4, 64, 96
        h = torch.randn((1, t_len, hc_mult, dim), dtype=torch.bfloat16, requires_grad=True)
        pre_mix = torch.softmax(torch.randn((1, t_len, hc_mult), dtype=torch.float32), dim=-1)
        pre_mix.requires_grad_(True)
        final_norm_w = torch.ones((dim,), dtype=torch.bfloat16)
        head_w = (torch.randn((vocab, dim), dtype=torch.float32) * 0.05).to(torch.bfloat16)
        head_packed = xo.ozaki_pack_weight_chunked(head_w, max_n_chunk=32)

        model_stub = SimpleNamespace(
            final_norm_weight=final_norm_w,
            norm_eps=1e-20,
            head_weight=head_w,
            head_packed=head_packed,
        )
        gen_pos = torch.tensor([1, 2, 4, 5], dtype=torch.int64)
        targets = torch.tensor([3, 17, 42, 88], dtype=torch.int64)

        with torch.no_grad():
            hf_ref = XArchLayer._hc_pre(h, pre_mix)
            hn_ref = xo.rmsnorm_xarch(hf_ref, final_norm_w, 1e-20)
            logits_ref = xo.ozaki_matmul_packed(
                hn_ref[0].index_select(0, gen_pos), head_packed, out_dtype=torch.float32
            )
            lps_ref = xo.log_softmax_xarch(logits_ref).gather(1, targets.unsqueeze(-1)).squeeze(-1)

        chosen_lp = _CanonicalHeadLogprobAutograd.apply(h, pre_mix, model_stub, gen_pos, targets)
        for a, b in zip(chosen_lp.detach().tolist(), lps_ref.tolist()):
            self.assertEqual(_u32(a), _u32(b))

        weights = torch.tensor([1.0, -0.5, 0.75, -1.25], dtype=torch.float32)
        (-(chosen_lp * weights).sum()).backward()
        gh_custom = h.grad.detach().float().clone()
        gpm_custom = pre_mix.grad.detach().float().clone()

        h2 = h.detach().clone().requires_grad_(True)
        pm2 = pre_mix.detach().clone().requires_grad_(True)
        h_final_2 = (pm2.unsqueeze(-1) * h2.float()).sum(dim=2).to(torch.bfloat16)
        xf = h_final_2.float()
        h_norm_2 = (final_norm_w.float() * xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-20)).to(
            torch.bfloat16
        )
        logits_2 = F.linear(h_norm_2[0].index_select(0, gen_pos), head_w).float()
        chosen_2 = F.log_softmax(logits_2, dim=-1).gather(1, targets.unsqueeze(-1)).squeeze(-1)
        (-(chosen_2 * weights).sum()).backward()

        self.assertGreater(F.cosine_similarity(gh_custom.flatten(), h2.grad.float().flatten(), dim=0).item(), 0.999)
        self.assertGreater(F.cosine_similarity(gpm_custom.flatten(), pm2.grad.float().flatten(), dim=0).item(), 0.999)

    def test_canonical_layer_autograd_exact_forward_and_nonzero_lora_grads(self) -> None:
        import torch.nn.functional as F
        from dsv41_950_trainer import _CanonicalLayerAutograd, _sync_live_lora_to_layer

        torch.manual_seed(13)
        t_len, hc_mult, dim, rank = 5, 4, 16, 2
        h = torch.randn((1, t_len, hc_mult, dim), dtype=torch.bfloat16, requires_grad=True)
        pm = torch.softmax(torch.randn((1, t_len, hc_mult), dtype=torch.float32), dim=-1)
        pm.requires_grad_(True)
        lora_8 = tuple(
            torch.nn.Parameter(torch.randn((rank, dim), dtype=torch.float32) * 0.1)
            if i % 2 == 0
            else torch.nn.Parameter(torch.randn((dim, rank), dtype=torch.float32) * 0.1)
            for i in range(8)
        )

        class _MockLayer:
            device = torch.device("cpu")
            lora: dict = {}

            def forward_batch(self, h_in, pm_in, all_pos, spans, req_l_states, req_shareds, engram_emb_bf16=None):
                a0, b0 = self.lora["wq_a"]
                x0 = h_in[:, :, 0, :]
                delta = xo.ozaki_matmul_bf16(xo.ozaki_matmul_bf16(x0, a0, torch.bfloat16), b0, torch.float32)
                out_h = (h_in.float() + delta.unsqueeze(2) * 0.1).to(torch.bfloat16)
                out_pm = (pm_in * 0.5 + 0.125).to(torch.float32)
                req_shareds[0]["touched"] = True
                return out_h, out_pm

        class _MockTrainer:
            def _forward_layer_diff_with_lora(self, layer, h_r, pm_r, shared_r, lora_r):
                a0, b0 = lora_r[0].to(torch.bfloat16), lora_r[1].to(torch.bfloat16)
                x0 = h_r[:, :, 0, :]
                delta = F.linear(F.linear(x0, a0), b0).float()
                out_h = (h_r.float() + delta.unsqueeze(2) * 0.1).to(torch.bfloat16)
                out_pm = (pm_r * 0.5 + 0.125).to(torch.float32)
                return out_h, out_pm

        layer = _MockLayer()
        trainer = _MockTrainer()
        spans = [(0, 2, 0), (2, 5, 0)]
        all_pos = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int64)
        req_shareds = [{"tag": 0}, {"tag": 1}]
        box = [None]

        _sync_live_lora_to_layer(layer, lora_8)
        with torch.no_grad():
            h_ref, pm_ref = layer.forward_batch(h, pm, all_pos, spans, [{}, {}], [dict(s) for s in req_shareds])

        h_out, pm_out = _CanonicalLayerAutograd.apply(
            h, pm, *lora_8, trainer, layer, all_pos, spans, req_shareds, box
        )
        self.assertTrue(box[0][0]["touched"])
        self.assertEqual(
            h_out.detach().view(torch.uint8).numpy().tobytes(),
            h_ref.detach().view(torch.uint8).numpy().tobytes(),
        )
        self.assertEqual(
            pm_out.detach().view(torch.uint8).numpy().tobytes(),
            pm_ref.detach().view(torch.uint8).numpy().tobytes(),
        )

        (h_out.float().square().mean() + pm_out.square().mean()).backward()
        self.assertIsNotNone(h.grad)
        self.assertIsNotNone(pm.grad)
        self.assertGreater(lora_8[0].grad.abs().sum().item(), 0.0)
        self.assertGreater(lora_8[1].grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
