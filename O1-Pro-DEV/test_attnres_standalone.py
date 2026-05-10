"""Quick standalone test for Block AttnRes — no heavy imports."""
import torch
import torch.nn.functional as F

EPS = 1e-6

def test_depth_attn():
    """Test depth-wise attention: softmax over N blocks, NOT over sequence."""
    torch.manual_seed(42)
    N, B, T, D = 4, 2, 8, 32  # 4 blocks, batch=2, seq=8, dim=32

    # Block representations
    block_reps = torch.randn(N, B, T, D)

    # Pseudo-query (one per layer)
    pq = torch.randn(D)

    # === Depth-wise attention (CORRECT per paper) ===
    vals = block_reps.float()
    rms = (vals.pow(2).mean(dim=-1, keepdim=True) + EPS).rsqrt()
    keys = vals * rms  # [N, B, T, D]

    # Logits: q · k for each source block
    logits = torch.einsum("d, nbtd -> nbt", pq.float(), keys)  # [N, B, T]

    # Softmax over DEPTH (dim=0, the N dimension)
    weights = F.softmax(logits, dim=0)  # [N, B, T]

    # Verify weights sum to 1 over depth
    weight_sum = weights.sum(dim=0)  # [B, T] — should be ~1.0
    assert torch.allclose(weight_sum, torch.ones_like(weight_sum), atol=1e-5), \
        f"Weights don't sum to 1! Mean: {weight_sum.mean()}"

    # Weighted sum over blocks
    out = (weights.unsqueeze(-1) * vals).sum(dim=0)  # [B, T, D]
    assert out.shape == (B, T, D), f"Wrong shape: {out.shape}"

    # Check finite
    assert not torch.isnan(out).any(), "NaN in output!"
    assert not torch.isinf(out).any(), "Inf in output!"

    print("[PASS] Depth-wise attention: correct softmax over N blocks")
    print(f"  Weights shape: {weights.shape} (softmax over dim=0, N={N} blocks)")
    print(f"  Output shape: {out.shape}")
    print(f"  Weight sum (should=1.0): {weight_sum.mean():.6f}")
    print(f"  Output mean: {out.mean():.4f}, std: {out.std():.4f}")

def test_online_softmax_merge():
    """Test Phase 2 online softmax merge."""
    B, T, D = 2, 8, 32
    intra = torch.randn(B, T, D)
    inter = torch.randn(B, T, D)
    pq = torch.randn(D)
    inter_lse = torch.randn(B, T)

    # Compute merge
    rms = (intra.float().pow(2).mean(dim=-1, keepdim=True) + EPS).rsqrt()
    intra_logit = (intra.float() * rms * pq.float()).sum(dim=-1)  # [B, T]
    p_intra = torch.sigmoid(intra_logit - inter_lse)  # [B, T]
    merged = inter.float() + p_intra.unsqueeze(-1) * (intra.float() - inter.float())

    assert merged.shape == (B, T, D)
    assert not torch.isnan(merged).any()
    print("[PASS] Online softmax merge: correct shape and finite output")

def test_block_accumulation():
    """Test full block accumulation flow."""
    n_layers, d_model, block_size = 8, 32, 4
    B, T = 2, 8

    embedding = torch.randn(B, T, d_model)
    blocks = [embedding]  # b0 = embedding
    partial_block = None

    for li in range(n_layers):
        # Simulate layer output
        layer_out = torch.randn(B, T, d_model) * 0.1

        if partial_block is None:
            partial_block = layer_out
        else:
            partial_block = partial_block + layer_out

        if (li + 1) % block_size == 0:
            blocks.append(partial_block)
            partial_block = None

    n_blocks = len(blocks)
    print(f"[PASS] Block accumulation: {n_blocks} blocks from {n_layers} layers (block_size={block_size})")
    assert n_blocks == 1 + n_layers // block_size  # embedding + completed blocks

if __name__ == "__main__":
    print("=" * 60)
    print("  O1-Pro Block AttnRes — Standalone Tests")
    print("=" * 60)
    test_depth_attn()
    test_online_softmax_merge()
    test_block_accumulation()
    print("=" * 60)
    print("  ALL TESTS PASSED")
    print("=" * 60)
