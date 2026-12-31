"""Patch executor.py (commit_exact / commit_weight in greedy_swap) and run_sdar.py routing audit."""
import sys
from pathlib import Path


def sub(path, old, new):
    p = Path(path)
    s = p.read_text()
    assert s.count(old) == 1, (str(p), old[:80], s.count(old))
    p.write_text(s.replace(old, new, 1))


def patch_executor(path):
    sub(
        path,
        "def greedy_swap(topk_ids, topk_weights, logits, resident, mode, lam=0.01, cap=2, max_step=16):",
        "def greedy_swap(topk_ids, topk_weights, logits, resident, mode, lam=0.01, cap=2, max_step=16,\n"
        "                commit_exact=False, commit_weight=1.0):",
    )
    sub(
        path,
        """    native_sum = float(sum(sc[t, sorted(Ns[t])].sum() for t in range(T) if Ns[t]))
    cands = sorted(set().union(*Ns) - resident) if any(Ns) else []
    pool = set(resident)
    limit = max_step if mode == "lam" else int(cap)
    threshold = lam * native_sum if mode == "lam" else 0.0   # cap: no price cutoff, only the budget
    chosen = []
    for _ in range(max(0, limit)):
        rem = [e for e in cands if e not in pool]
        if not rem or not pool:
            break
        pt = torch.tensor(sorted(pool), dtype=torch.long)
        kk = min(K, pt.numel())
        if kk >= K:
            cut = sc[:, pt].topk(K, dim=-1).values[:, -1]
        else:                       # pool smaller than K: every candidate enters
            cut = torch.full((T,), -1e9, dtype=sc.dtype)
        gain = torch.clamp(sc[:, torch.tensor(rem, dtype=torch.long)] - cut[:, None],
                           min=0.0).sum(dim=0)
        j = int(torch.argmax(gain))
        g = float(gain[j])
        if g <= 0.0 or g <= threshold:
            break
        pool.add(rem[j])
        chosen.append(rem[j])
    pt = torch.tensor(sorted(pool), dtype=torch.long)
    kk = min(K, pt.numel())
    vals, pos = sc[:, pt].topk(kk, dim=-1)
    new_ids = pt[pos]
    w = vals / vals.sum(dim=-1, keepdim=True)
    if kk < K:
        pad = K - kk
        new_ids = torch.cat([new_ids, torch.full((T, pad), -1, dtype=new_ids.dtype)], dim=1)
        w = torch.cat([w, torch.zeros((T, pad), dtype=w.dtype)], dim=1)""",
        """    pool = set(resident)
    exact_commit = (mode == "lam" and commit_exact and T == 2 * BLOCK)
    if exact_commit:
        for t in range(BLOCK):
            pool.update(Ns[t])
        act_rows = list(range(BLOCK, T))
        native_sum = float(sum(sc[t, sorted(Ns[t])].sum() for t in act_rows if Ns[t]))
        cands = sorted((set().union(*Ns[BLOCK:]) if any(Ns[BLOCK:]) else set()) - pool)
        sc_act = sc[BLOCK:]
        row_w = None
    else:
        native_sum = float(sum(sc[t, sorted(Ns[t])].sum() for t in range(T) if Ns[t]))
        cands = sorted(set().union(*Ns) - resident) if any(Ns) else []
        sc_act = sc
        if mode == "lam" and T == 2 * BLOCK and commit_weight != 1.0:
            row_w = torch.tensor([float(commit_weight)] * BLOCK + [1.0] * BLOCK, dtype=sc.dtype)
        else:
            row_w = None
    limit = max_step if mode == "lam" else int(cap)
    threshold = lam * native_sum if mode == "lam" else 0.0   # cap: no price cutoff, only the budget
    chosen = []
    for _ in range(max(0, limit)):
        rem = [e for e in cands if e not in pool]
        if not rem or not pool:
            break
        pt = torch.tensor(sorted(pool), dtype=torch.long)
        kk = min(K, pt.numel())
        if kk >= K:
            cut = sc_act[:, pt].topk(K, dim=-1).values[:, -1]
        else:                       # pool smaller than K: every candidate enters
            cut = torch.full((sc_act.shape[0],), -1e9, dtype=sc.dtype)
        diff = torch.clamp(sc_act[:, torch.tensor(rem, dtype=torch.long)] - cut[:, None], min=0.0)
        gain = (diff * row_w[:, None]).sum(dim=0) if row_w is not None else diff.sum(dim=0)
        j = int(torch.argmax(gain))
        g = float(gain[j])
        if g <= 0.0 or g <= threshold:
            break
        pool.add(rem[j])
        chosen.append(rem[j])
    pt = torch.tensor(sorted(pool), dtype=torch.long)
    kk = min(K, pt.numel())
    vals, pos = sc[:, pt].topk(kk, dim=-1)
    new_ids = pt[pos]
    w = vals / vals.sum(dim=-1, keepdim=True)
    if kk < K:
        pad = K - kk
        new_ids = torch.cat([new_ids, torch.full((T, pad), -1, dtype=new_ids.dtype)], dim=1)
        w = torch.cat([w, torch.zeros((T, pad), dtype=w.dtype)], dim=1)
    if exact_commit:
        new_ids = new_ids.to(topk_ids.dtype)
        w = w.to(topk_weights.dtype)
        new_ids[:BLOCK] = topk_ids[:BLOCK].cpu()
        w[:BLOCK] = topk_weights[:BLOCK].cpu()""",
    )
    sub(
        path,
        """                new_ids, new_weights = greedy_swap(
                    topk_ids, topk_weights, logits, resident, mode,
                    lam=float(os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA", "0.01")),
                    cap=int(os.environ.get("SDAR_BOUNDARY_SWAP_CAP", "2")),
                )""",
        """                new_ids, new_weights = greedy_swap(
                    topk_ids, topk_weights, logits, resident, mode,
                    lam=float(os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA", "0.01")),
                    cap=int(os.environ.get("SDAR_BOUNDARY_SWAP_CAP", "2")),
                    commit_exact=os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
                    commit_weight=float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
                )""",
    )
    compile(Path(path).read_text(), str(path), "exec")


def patch_run_sdar(path):
    sub(
        path,
        '''        "price": float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA"]),
    }''',
        '''        "price": float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA"]),
        "commit_exact": os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
        "commit_weight": float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
    }''',
    )
    compile(Path(path).read_text(), str(path), "exec")


if __name__ == "__main__":
    patch_executor(sys.argv[1])
    patch_run_sdar(sys.argv[2])
    print("PATCH_OK", sys.argv[1], sys.argv[2])
