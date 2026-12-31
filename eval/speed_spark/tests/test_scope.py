"""Verify the swap scope gate: T=4 needs DENOISE, T=8 always, other shapes never."""

import torch

from sglang.srt.layers.moe.paged_experts.executor import boundary_swap, greedy_swap

E, K, BLOCK = 128, 8, 4


def case(rows, seed=0):
    torch.manual_seed(seed)
    logits = torch.randn(rows, E)
    scores = torch.softmax(logits, dim=-1)
    topk = torch.topk(scores, K, dim=-1)
    resident = set(range(24, 56))
    return topk.indices, topk.values / topk.values.sum(-1, keepdim=True), logits, resident


def check(rows, mode, denoise, expect_change):
    ids, weights, logits, resident = case(rows)
    new_ids, new_weights = boundary_swap(
        ids, weights, logits, resident, mode, alpha=0.42, denoise=denoise
    )
    changed = not torch.equal(new_ids, ids)
    assert changed == expect_change, (rows, mode, denoise, changed)
    assert new_ids.shape == ids.shape
    assert torch.allclose(new_weights.sum(-1), torch.ones(rows), atol=1e-5)
    print(f"boundary rows={rows:3d} mode={mode:6s} denoise={int(denoise)} changed={changed}")


def main():
    check(4, "all", False, False)
    check(4, "all", True, True)
    check(8, "all", False, True)
    check(8, "b_only", False, True)
    check(108, "all", True, False)

    ids, weights, logits, resident = case(4)
    new_ids, _ = greedy_swap(ids, weights, logits, resident, "lam", lam=0.01)
    assert not torch.equal(new_ids, ids)
    print("greedy  rows=  4 mode=lam    changed=True")
    ids, weights, logits, resident = case(108)
    new_ids, _ = greedy_swap(ids, weights, logits, resident, "lam", lam=0.01)
    assert torch.equal(new_ids, ids)
    print("greedy  rows=108 mode=lam    changed=False")


if __name__ == "__main__":
    main()
