"""M22.2 offline residency-policy simulator on the recorded fixed-stream trace.

Input: _m22_trace.npz from probe/m22_trace.py (prefill topk_idx, decode topk_idx).
Policies (per layer, capacity C=208 slots):
  lru            current runtime: after prefill keep top-C by count (LRU order = ascending
                 (count, last_pos)); decode miss -> evict LRU front (no protection).
  fixed(F)       fixed/elastic partition: top-F prefill experts are pinned; remaining E=C-F
                 slots are an LRU pool (init = prefill ranks F..C-1, rest free); decode
                 misses allocate from free / evict LRU inside the elastic pool only.
  fixed_lfu(F)   same partition, but elastic eviction picks the lowest prefill-count
                 member (ties: LRU), i.e. fMoE-style P ~ 1/(p*freq) without p.
  oracle_static  keep top-C by total decode frequency (upper bound for any static set).
  fixed_recency  fixed = experts of the last W prompt tokens (by decode-relevant recency),
                 rest LRU pool.
"""
import argparse
from collections import OrderedDict

import numpy as np

C = 208


def layer_prefill_stats(pre_np):
    """counts [512], lastpos [512] (position in the flattened 504*8 sequence)."""
    flat = pre_np.reshape(-1).astype(np.int64)
    counts = np.bincount(flat, minlength=512)
    lastpos = np.full(512, -1, dtype=np.int64)
    for i, e in enumerate(flat):
        lastpos[e] = i
    return counts, lastpos


def run_policy(layers, policy, F=0, C=C):
    """layers: list of dict(counts, lastpos, decode[T,8]). Returns misses per step."""
    T = layers[0]["decode"].shape[0]
    step_misses = np.zeros(T, dtype=np.int64)
    tot_miss = 0
    tot_look = 0
    for L in layers:
        counts, lastpos, dec = L["counts"], L["lastpos"], L["decode"]
        E = C
        fixed = set()
        elastic = OrderedDict()
        free = E
        oracle_set = None
        if policy == "oracle_static":
            dfreq = np.bincount(dec.reshape(-1).astype(np.int64), minlength=512)
            oracle_set = set(int(e) for e in np.argsort(-dfreq)[:C])
            free = 0
        elif policy == "lru":
            order = sorted(range(512), key=lambda e: (counts[e], lastpos[e]), reverse=True)
            keep = [e for e in order if counts[e] > 0][:C]
            # LRU order: front = least (count,lastpos) -> insert ascending
            for e in reversed(keep):
                elastic[int(e)] = None
            free = E - len(elastic)
        elif policy in ("fixed", "fixed_lfu"):
            order = sorted(range(512), key=lambda e: (counts[e], lastpos[e]), reverse=True)
            ranked = [e for e in order if counts[e] > 0]
            fixed = set(int(e) for e in ranked[:F])
            for e in reversed(ranked[F:C]):
                elastic[int(e)] = None
            free = E - len(elastic)
        elif policy == "fixed_recency":
            # fixed = experts of the last W tokens of the prompt (count>0) ranked by recency
            W = F
            tail = L["pre_np"].reshape(-1)[-W * 8:] if "pre_np" in L else None
            rec = []
            for e in reversed(tail.tolist()):
                if e not in rec:
                    rec.append(e)
            fixed = set(int(e) for e in rec[:F])
            order = sorted(range(512), key=lambda e: (counts[e], lastpos[e]), reverse=True)
            ranked = [e for e in order if counts[e] > 0 and e not in fixed]
            for e in reversed(ranked[: C - len(fixed)]):
                elastic[int(e)] = None
            free = E - len(elastic)
        else:
            raise ValueError(policy)
        for t in range(T):
            m = 0
            for e in dec[t].tolist():
                e = int(e)
                if oracle_set is not None:
                    if e not in oracle_set:
                        m += 1
                    continue
                if e in fixed:
                    continue
                if e in elastic:
                    elastic.move_to_end(e)
                    continue
                m += 1
                if free > 0:
                    free -= 1
                else:
                    if policy == "fixed_lfu":
                        victim = min(elastic, key=lambda k: (counts[k], lastpos[k]))
                        elastic.pop(victim)
                    else:
                        elastic.popitem(last=False)
                elastic[e] = None
            step_misses[t] += m
            tot_miss += m
            tot_look += len(dec[t])
    return step_misses, tot_miss, tot_look


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=r"C:/LLaDA3-ROCm/logs/_m22_trace.npz")
    ap.add_argument("--cap", type=int, default=C)
    args = ap.parse_args()
    d = np.load(args.trace)
    pre, dec = d["prefill"], d["decode"]  # [L,P,K], [T,L,K]
    Ln, T = pre.shape[0], dec.shape[0]
    layers = []
    for li in range(Ln):
        counts, lastpos = layer_prefill_stats(pre[li])
        layers.append(dict(counts=counts, lastpos=lastpos, decode=dec[:, li, :], pre_np=pre[li]))

    # union sizes
    union_pre = [int((L["counts"] > 0).sum()) for L in layers]
    union_dec = [len(set(L["decode"].reshape(-1).tolist())) for L in layers]
    print(f"layers={Ln} steps={T} cap={args.cap}")
    print(f"prefill union per layer: mean {np.mean(union_pre):.1f} min {min(union_pre)} max {max(union_pre)}")
    print(f"decode  union per layer: mean {np.mean(union_dec):.1f} min {min(union_dec)} max {max(union_dec)}")

    def report(name, sm, tm, tl):
        nz = int((sm > 0).sum())
        print(f"{name:22s} miss={tm:5d}/{tl} hit={1-tm/tl:.4f} miss/step={tm/T:6.2f} "
              f"steps_with_miss={nz}/{T} max_step_miss={int(sm.max())} "
              f"median_step_miss={int(np.median(sm))}")

    sm, tm, tl = run_policy(layers, "lru", C=args.cap)
    report("lru (baseline)", sm, tm, tl)
    sm, tm, tl = run_policy(layers, "oracle_static", C=args.cap)
    report("oracle_static", sm, tm, tl)
    for F in (0, 16, 32, 48, 64, 96, 128, 160):
        if F == 0:
            continue
        sm, tm, tl = run_policy(layers, "fixed", F=F, C=args.cap)
        report(f"fixed(F={F})", sm, tm, tl)
    for F in (32, 64, 96, 128):
        sm, tm, tl = run_policy(layers, "fixed_lfu", F=F, C=args.cap)
        report(f"fixed_lfu(F={F})", sm, tm, tl)


if __name__ == "__main__":
    main()


def run_adaptive(layers, mode, w=8, alpha=1.0, C=208):
    """Two-phase: run plain LRU for the first w decode steps while counting decode
    hits per expert, then re-rank the arena by prefill_count + alpha*decode_count
    and continue LRU (and optionally refresh every `w` steps when mode='refresh')."""
    T = layers[0]["decode"].shape[0]
    step_misses = np.zeros(T, dtype=np.int64)
    tot_miss = 0
    tot_look = 0
    for L in layers:
        counts, lastpos, dec = L["counts"], L["lastpos"], L["decode"]
        dec_count = np.zeros(512, dtype=np.int64)
        elastic = OrderedDict()
        order = sorted(range(512), key=lambda e: (counts[e], lastpos[e]))
        for e in [e for e in order if counts[e] > 0][:C]:
            elastic[int(e)] = None
        for t in range(T):
            if t > 0 and (t % w == 0 if mode == "refresh" else t == w):
                score = counts.astype(np.float64) + alpha * dec_count
                keep = sorted([e for e in range(512) if score[e] > 0],
                              key=lambda e: (score[e], lastpos[e]))
                keep = keep[-C:]
                elastic = OrderedDict((int(e), None) for e in keep)  # front = lowest score
            m = 0
            for e in dec[t].tolist():
                e = int(e)
                if e in elastic:
                    elastic.move_to_end(e)
                else:
                    m += 1
                    if len(elastic) >= C:
                        elastic.popitem(last=False)
                    elastic[e] = None
                dec_count[e] += 1
            step_misses[t] += m
            tot_miss += m
            tot_look += len(dec[t])
    return step_misses, tot_miss, tot_look
