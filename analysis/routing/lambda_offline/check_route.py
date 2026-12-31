"""Compare the optional online routing objective with the offline selector."""
import ast
from pathlib import Path
import os
import numpy as np
import torch

torch.set_num_threads(1)
rng = np.random.default_rng(909)
p = Path("overlay/sglang/srt/layers/moe/paged_experts/executor.py")
s = p.read_text()
online = next(f for f in ast.walk(ast.parse(s)) if isinstance(f, ast.FunctionDef) and f.name == "greedy_swap")
space = dict(torch=torch, os=os, BLOCK=4, _LAST_DECISION={})
exec(ast.get_source_segment(s, online), space)
selector = space["greedy_swap"]

r = Path("replay_guard_fine.py").read_text()
offline = next(f for f in ast.walk(ast.parse(r)) if isinstance(f, ast.FunctionDef) and f.name == "trajectory")
code = ast.unparse(offline).replace("return [(needed, losses, top1_changes, tv)]", "return ids")
case = 0
for T in (4, 8):
    K = 8
    for i in range(128):
        lg = torch.from_numpy((rng.normal(size=(T,128))*rng.uniform(.7,4.5)).astype(np.float32))
        scores = lg.softmax(-1)
        w, ids = scores.topk(K)
        prob = scores.numpy()
        native = ids.numpy()
        row = np.arange(T)
        orig = np.take_along_axis(prob,native,axis=1).sum(axis=1)
        top1 = native[:,0]
        nsum = float(orig.sum())
        dst = set(native.flat)
        is_native = np.zeros_like(prob,dtype=bool)
        is_native[row[:,None],native] = True
        env = dict(np=np, prob=prob, T=T, K=K, orig=orig, nsum=nsum, is_native=is_native, dst=dst, row=row, top1=top1)
        exec(code,env)
        res = set(map(int,rng.choice(128,32,replace=False)))
        for share,beta,price in ((0.,4,.020),(.2,4,.024),(.4,4,.029),(.5,7,.037),(.6,4,.033)):
            method = ("guardmix",beta,.1,share) if share else ("relative",beta,.1)
            expect = env["trajectory"](res, method, [price])
            actual, weight = selector(ids,w,lg,res,"lam",lam=price,tail_beta=beta,relative_tail=True,native_gain_share=share)
            assert np.array_equal(expect,actual.numpy()), (T,i,share,expect,actual)
            assert torch.allclose(weight.sum(dim=1),torch.ones(T),atol=1e-6)
            case += 1
print(f"{case} matched routing decisions and normalized returned weights")
