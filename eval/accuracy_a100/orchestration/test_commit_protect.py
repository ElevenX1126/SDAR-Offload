"""Unit test for commit_exact and commit_weight in greedy_swap."""
import torch
from sglang.srt.layers.moe.paged_experts.executor import greedy_swap

torch.manual_seed(0)
res = set(range(32))

# 1. T=4 must be identical under default, commit_exact=True, commit_weight=4.0
lg4 = torch.randn(4, 128)
sc4 = lg4.softmax(-1)
w4, id4 = sc4.topk(8, dim=-1)
w4 = w4 / w4.sum(-1, keepdim=True)
b4, bw4 = greedy_swap(id4, w4, lg4, res, "lam", lam=0.015)
e4, ew4 = greedy_swap(id4, w4, lg4, res, "lam", lam=0.015, commit_exact=True)
c4, cw4 = greedy_swap(id4, w4, lg4, res, "lam", lam=0.015, commit_weight=4.0)
assert torch.equal(b4, e4) and torch.equal(bw4, ew4)
assert torch.equal(b4, c4) and torch.equal(bw4, cw4)

# 2. T=8 commit_exact preserves rows 0..3 identically and lets rows 4..7 reuse loaded commit experts
lg8 = torch.full((8, 128), -4.0)
lg8[:, :32] = 0.0
# Put high-score non-resident experts on rows 0..3 (experts 40..47) and share 40 with row 4
lg8[:4, 40:48] = 2.0
lg8[4, 40] = 2.5
# Put a modest non-resident expert 60 only on row 5 (won't pass high lam=0.5)
lg8[5, 60] = 0.5
sc8 = lg8.softmax(-1)
w8, id8 = sc8.topk(8, dim=-1)
w8 = w8 / w8.sum(-1, keepdim=True)
ex_ids, ex_w = greedy_swap(id8, w8, lg8, res, "lam", lam=0.5, commit_exact=True)
assert torch.equal(ex_ids[:4], id8[:4]) and torch.equal(ex_w[:4], w8[:4])
assert 40 in ex_ids[4].tolist(), "draft row 4 should freely reuse commit-loaded expert 40"
assert 60 not in ex_ids[5].tolist(), "draft row 5 should not load low-gain expert 60 at lam=0.5"
assert torch.allclose(ex_w.sum(-1), torch.ones(8), atol=1e-5)

# 3. T=8 commit_weight=4.0 loads a commit expert that fails at weight=1.0
lgw = torch.full((8, 128), -5.0)
lgw[:, :32] = 0.0
# Expert 50 wanted only by row 0: gain ~0.066; threshold at lam=0.05 is ~0.10 (< 4*0.066)
lgw[0, 50] = 1.2
scw = lgw.softmax(-1)
ww, idw = scw.topk(8, dim=-1)
ww = ww / ww.sum(-1, keepdim=True)
g1, _ = greedy_swap(idw, ww, lgw, res, "lam", lam=0.05, commit_weight=1.0)
g4, gw4 = greedy_swap(idw, ww, lgw, res, "lam", lam=0.05, commit_weight=4.0)
assert 50 not in g1[0].tolist(), "at weight=1.0 expert 50 should be skipped"
assert 50 in g4[0].tolist(), "at weight=4.0 expert 50 should be loaded"
assert torch.allclose(gw4.sum(-1), torch.ones(8), atol=1e-5)

print("COMMIT_PROTECT_UNIT_TEST_OK")
