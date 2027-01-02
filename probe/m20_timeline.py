"""M20.1 unified decode-step timeline (host segments + GPU event spans, 40 layers).

One AR decode step (forward + lm_head + cast + argmax + final sync) on the real
42-layer model is split into:

  host leaves (sum == wall, closure residual reported in ms):
    emb / in_norm[i] / attn[i] / post_norm[i] / mlp[i] / final_norm
    residual_gap[i] (inside layer, outside its 4 submodules)
    lm_head / cast / argmax / sync_end
    fwd_other (inside forward_step, outside layers/emb/norm: python loop, out()
               handling)
  MoE internals (sub-segments of mlp[i], from the ``rt._moe_prof`` hooks that
  already live in stream_model.py):
    gate / sync (topk_idx.cpu) / submit / load (= load_wait + load_copy)
    g_idx / g_flat / replay / shared / mlp_py (remainder = weighted sum, python)
  GPU event spans (pairs around attn / mlp / gate / replay / shared / load)
  Four-category roll-up: sync / wait / launch / python.

Usage:
  python probe/m20_timeline.py --out C:/LLaDA3-ROCm/logs/_m20_timeline.json
  python probe/m20_timeline.py --short-prompt          # 5-token prompt like m18
  python probe/m20_timeline.py --no-events --steps 8   # pure host timing
"""
import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = os.environ.get("LLADA3_Q4_DIR", r"C:/LLaDA3-ROCm/q4_sym_m18")
PROMPT_FILE = r"C:/LLaDA3-ROCm/prompt512.txt"
SHORT_PROMPT = [678, 7706, 300, 11406, 341]

MOE_KEYS = ("gate", "sync", "submit", "load", "g_idx", "g_flat", "replay")
PER_KEYS = ("layer_total", "in_norm", "attn", "post_norm", "mlp",
            "gate", "sync", "submit", "load", "load_wait", "g_idx", "g_flat",
            "replay", "shared", "misses")


class _Fut:
    """Proxy around a read future that attributes time spent in .result()."""

    __slots__ = ("_f", "_tl", "_layer")

    def __init__(self, f, tl, layer):
        self._f, self._tl, self._layer = f, tl, layer

    def result(self):
        t0 = time.perf_counter()
        r = self._f.result()
        self._tl.per["load_wait"][self._layer] += time.perf_counter() - t0
        return r


class Timeline:
    def __init__(self, rt, per_layer, use_events=True):
        self.rt = rt
        self.P = per_layer
        self.use_events = use_events
        self.n = len(rt.layers)
        self.prof = defaultdict(float)
        rt._moe_prof = self.prof
        self.per = {k: [0.0] * self.n for k in PER_KEYS}
        self.gpu = defaultdict(lambda: [0.0] * self.n)
        self.seg = defaultdict(float)       # step-level scalars (sum over steps)
        self.step_walls = []
        self.step_rows = []
        self.n_steps = 0
        self._ev = {}
        self._grec = []
        self._install()

    # ---- event pool ----------------------------------------------------
    def _pair(self, i, kind):
        p = self._ev.get((i, kind))
        if p is None:
            p = self._ev[(i, kind)] = (torch.cuda.Event(enable_timing=True),
                                       torch.cuda.Event(enable_timing=True))
        return p

    def _ev_begin(self, i, kind):
        if not self.use_events:
            return None
        p = self._pair(i, kind)
        p[0].record()
        return p

    def _ev_end(self, i, kind, p):
        if p is not None:
            p[1].record()
            self._grec.append((i, kind, p[0], p[1]))

    # ---- install -------------------------------------------------------
    def _install(self):
        rt = self.rt
        for i, layer in enumerate(rt.layers):
            self._wrap_layer(layer, i)
            self._wrap_leaf(layer.input_layernorm, "in_norm", i)
            self._wrap_leaf(layer.post_attention_layernorm, "post_norm", i)
            self._wrap_attn(layer, i)
            self._wrap_mlp(layer.mlp, i)
            se = getattr(layer.mlp, "shared_experts", None)
            if se is not None:
                self._wrap_shared(se, i)
                self._wrap_gate(layer.mlp.gate, i)
        self._wrap_leaf(rt.model.word_embeddings, "emb", None)
        self._wrap_leaf(rt.model.norm, "final_norm", None)

        orig_submit = rt._decode_submit_misses

        def submit_wrap(layer_idx, experts):
            futs = orig_submit(layer_idx, experts)
            self.per["misses"][layer_idx] += len(experts)
            return [_Fut(f, self, layer_idx) for f in futs]

        rt._decode_submit_misses = submit_wrap

        orig_run = rt._run_expert_graph

        def run_wrap(layer_idx, rows, flat, lim, *a, **kw):
            p = self._ev_begin(layer_idx, "replay")
            out = orig_run(layer_idx, rows, flat, lim, *a, **kw)
            self._ev_end(layer_idx, "replay", p)
            return out

        rt._run_expert_graph = run_wrap

        orig_load = rt._decode_load_misses_packed

        def load_wrap(layer_idx, experts, futs):
            p = None
            if self.use_events:
                p = self._pair(layer_idx, "load")
                p[0].record()
            out = orig_load(layer_idx, experts, futs)
            if p is not None:
                p[1].record()
                self._grec.append((layer_idx, "load", p[0], p[1]))
            return out

        rt._decode_load_misses_packed = load_wrap

    def _wrap_layer(self, layer, i):
        orig = layer.forward
        per = self.per

        def fwd(*a, **kw):
            t0 = time.perf_counter()
            out = orig(*a, **kw)
            per["layer_total"][i] += time.perf_counter() - t0
            return out

        layer.forward = fwd

    def _wrap_leaf(self, mod, key, i):
        orig = mod.forward
        per, seg = self.per, self.seg

        def fwd(*a, **kw):
            t0 = time.perf_counter()
            out = orig(*a, **kw)
            dt = time.perf_counter() - t0
            if i is None:
                seg[key] += dt
            else:
                per[key][i] += dt
            return out

        mod.forward = fwd

    def _wrap_attn(self, layer, i):
        attn = layer.attention
        orig = attn.forward
        per, seg = self.per, self.seg
        kind = "attn_mla" if layer.attention_layer_type == "attention" else "attn_kda"

        def fwd(*a, **kw):
            t0 = time.perf_counter()
            p = self._ev_begin(i, "attn")
            out = orig(*a, **kw)
            self._ev_end(i, "attn", p)
            dt = time.perf_counter() - t0
            per["attn"][i] += dt
            seg[kind] += dt
            return out

        attn.forward = fwd

    def _wrap_mlp(self, mlp, i):
        orig = mlp.forward
        per, prof = self.per, self.prof
        is_moe = hasattr(mlp, "gate")

        def fwd(*a, **kw):
            t0 = time.perf_counter()
            p = self._ev_begin(i, "mlp")
            if is_moe:
                before = {k: prof.get(k, 0.0) for k in MOE_KEYS}
            out = orig(*a, **kw)
            self._ev_end(i, "mlp", p)
            per["mlp"][i] += time.perf_counter() - t0
            if is_moe:
                for k in MOE_KEYS:
                    per[k][i] += prof.get(k, 0.0) - before[k]
            return out

        mlp.forward = fwd

    def _wrap_shared(self, se, i):
        orig = se.forward
        per = self.per

        def fwd(*a, **kw):
            t0 = time.perf_counter()
            p = self._ev_begin(i, "shared")
            out = orig(*a, **kw)
            self._ev_end(i, "shared", p)
            per["shared"][i] += time.perf_counter() - t0
            return out

        se.forward = fwd

    def _wrap_gate(self, gate, i):
        orig = gate.forward

        def fwd(*a, **kw):
            p = self._ev_begin(i, "gate")
            out = orig(*a, **kw)
            self._ev_end(i, "gate", p)
            return out

        gate.forward = fwd

    # ---- step boundary -------------------------------------------------
    def begin_step(self):
        self._grec.clear()
        self._step_miss = sum(self.per["misses"])

    def end_step(self, wall_s):
        torch.cuda.synchronize()
        if self.use_events:
            for (i, kind, e0, e1) in self._grec:
                dt = e0.elapsed_time(e1)
                self.gpu[kind][i] += dt
                self.gpu["_total"][i] += dt
        self.step_walls.append(wall_s * 1000)
        self.n_steps += 1
        self.step_rows.append(dict(
            wall_ms=round(wall_s * 1000, 2),
            hits=int(self.rt.stats.expert_hits),
            misses=int(self.rt.stats.expert_misses),
            gb=round(self.rt.stats.expert_bytes / 1e9, 3),
        ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warm", type=int, default=12)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--q4", default=Q4)
    ap.add_argument("--prompt-file", default=PROMPT_FILE)
    ap.add_argument("--short-prompt", action="store_true")
    ap.add_argument("--no-events", dest="events", action="store_false", default=True)
    ap.add_argument("--out", default=r"C:/LLaDA3-ROCm/logs/_m20_timeline.json")
    ap.add_argument("--csv", default=r"C:/LLaDA3-ROCm/logs/_m20_timeline.csv")
    args = ap.parse_args()

    if args.short_prompt:
        prompt = SHORT_PROMPT
        pname = "short5"
    else:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt = [int(x) for x in f.read().split()]
        pname = os.path.basename(args.prompt_file)

    t_init = time.time()
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=args.q4, per_layer_cache=args.per_layer,
                         expert_cache=args.per_layer * 40, resident_layers=True,
                         release_after_layer=False, packed_arena=True)
    init_s = time.time() - t_init
    t0 = time.perf_counter()
    ng = rt.prebuild_expert_graphs(sync=True)
    graph_s = time.perf_counter() - t0
    print(f"[init] {init_s:.1f}s alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
          f"graphs={ng} in {graph_s:.2f}s prompt={pname} n={len(prompt)}", flush=True)

    with torch.inference_mode():
        cache = TrackedCache()
        h, cache = rt.forward_step(torch.tensor([prompt], dtype=torch.long), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        torch.cuda.synchronize()
        for _ in range(args.warm):
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            nxt = int(torch.argmax(rt.logits(h).float()[0, -1]))
        torch.cuda.synchronize()

        tl = Timeline(rt, args.per_layer, use_events=args.events)
        # step-level scalars are accumulated here (wrapper around logits tail)
        S = tl.seg
        for _ in range(args.steps):
            tl.begin_step()
            h0, m0, b0 = rt.stats.expert_hits, rt.stats.expert_misses, rt.stats.expert_bytes
            t0 = time.perf_counter()
            h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
            t1 = time.perf_counter()
            logits = rt.logits(h)
            t2 = time.perf_counter()
            lg = logits.float()[0, -1]
            t3 = time.perf_counter()
            nxt = int(torch.argmax(lg))
            t4 = time.perf_counter()
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            S["fwd"] += t1 - t0
            S["lm_head"] += t2 - t1
            S["cast"] += t3 - t2
            S["argmax"] += t4 - t3
            S["sync_end"] += t5 - t4
            S["wall"] += t5 - t0
            S["hits"] += rt.stats.expert_hits - h0
            S["misses"] += rt.stats.expert_misses - m0
            S["gb"] += (rt.stats.expert_bytes - b0) / 1e9
            tl.end_step(t5 - t0)

    ns = tl.n_steps
    P = tl.P
    L = tl.n
    ms = lambda v: v * 1000.0  # noqa: E731

    def mean_layer(key, i):
        return ms(tl.per[key][i]) / ns

    # ---- per-layer table ------------------------------------------------
    per_layer = []
    for i in range(L):
        lt = mean_layer("layer_total", i)
        row = dict(layer=i)
        for k in ("in_norm", "attn", "post_norm", "mlp", "gate", "sync", "submit",
                  "load", "load_wait", "g_idx", "g_flat", "replay", "shared"):
            row[k] = round(mean_layer(k, i), 4)
        row["load_copy"] = round(row["load"] - row["load_wait"], 4)
        row["mlp_internals"] = round(row["gate"] + row["sync"] + row["submit"] + row["load"]
                                     + row["g_idx"] + row["g_flat"] + row["replay"]
                                     + row["shared"], 4)
        row["mlp_py"] = round(row["mlp"] - row["mlp_internals"], 4)
        row["residual_gap"] = round(lt - row["in_norm"] - row["attn"]
                                    - row["post_norm"] - row["mlp"], 4)
        row["misses"] = round(tl.per["misses"][i] / ns, 2)
        if args.events:
            for gk in ("attn", "mlp", "gate", "replay", "shared", "load"):
                row["gpu_" + gk] = round(tl.gpu[gk][i] / ns, 4)
        per_layer.append(row)

    # ---- step totals (ms/step, means over steps) -------------------------
    def tot(key):
        return sum(mean_layer(key, i) for i in range(L))

    attn = tot("attn")
    mlp = tot("mlp")
    gate, sync, submit = tot("gate"), tot("sync"), tot("submit")
    load, load_wait, load_copy = tot("load"), tot("load_wait"), tot("load") - tot("load_wait")
    g_idx, g_flat, replay, shared = tot("g_idx"), tot("g_flat"), tot("replay"), tot("shared")
    in_norm, post_norm = tot("in_norm"), tot("post_norm")
    emb, final_norm = ms(S["emb"]) / ns, ms(S["final_norm"]) / ns
    lm_head, cast, argmax, sync_end = (ms(S[k]) / ns for k in ("lm_head", "cast", "argmax", "sync_end"))
    fwd = ms(S["fwd"]) / ns
    wall = ms(S["wall"]) / ns
    layer_total = tot("layer_total")
    layer_gaps = layer_total - in_norm - attn - post_norm - mlp
    fwd_other = fwd - layer_total - emb - final_norm
    mlp_internals = gate + sync + submit + load + g_idx + g_flat + replay + shared
    mlp_py = mlp - mlp_internals
    attn_kda = ms(S["attn_kda"]) / ns
    attn_mla = ms(S["attn_mla"]) / ns

    leaves = dict(emb=emb, in_norm=in_norm, attn=attn, post_norm=post_norm, mlp=mlp,
                  layer_gaps=layer_gaps, final_norm=final_norm, lm_head=lm_head,
                  cast=cast, argmax=argmax, sync_end=sync_end, fwd_other=fwd_other)
    closure = wall - sum(leaves.values())

    cat = dict(
        sync=sync + argmax + sync_end,
        wait=load_wait,
        launch=(gate + submit + load_copy + g_idx + g_flat + replay + shared + attn
                + lm_head + cast + in_norm + post_norm + final_norm),
        python=mlp_py + layer_gaps + emb + fwd_other,
    )
    cat_sum = sum(cat.values())
    cat_gap = wall - cat_sum

    gpu_tot = {}
    if args.events:
        for gk in ("attn", "mlp", "gate", "replay", "shared", "load", "_total"):
            gpu_tot[gk] = round(sum(tl.gpu[gk][i] for i in range(L)) / ns, 3)
        gpu_tot["attn_kda"] = round(sum(tl.gpu["attn"][i] for i in range(L)
                                        if rt.layers[i].attention_layer_type != "attention") / ns, 3)
        gpu_tot["attn_mla"] = round(gpu_tot["attn"] - gpu_tot["attn_kda"], 3)
        # the attn graph host wrapper is one region; GPU span total for the other
        # regions is kept per entry (nested spans overlap, see README in output)

    res = dict(
        meta=dict(q4=args.q4, prompt=pname, prompt_tokens=len(prompt), steps=ns,
                  warm=args.warm, per_layer=args.per_layer, events=args.events,
                  init_s=round(init_s, 1), graph_s=round(graph_s, 2),
                  alloc_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                  peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                  kda_w8=getattr(rt, "kda_w8_modules", None),
                  torch=torch.__version__, time=time.strftime("%Y-%m-%d %H:%M:%S")),
        step=dict(wall_ms=round(wall, 2), tok_s=round(1000.0 / wall, 2),
                  median_ms=round(statistics.median(tl.step_walls), 2),
                  min_ms=round(min(tl.step_walls), 2), max_ms=round(max(tl.step_walls), 2),
                  hits=round(S["hits"] / ns, 1), misses=round(S["misses"] / ns, 1),
                  gb_per_tok=round(S["gb"] / ns, 4)),
        host=dict(
            emb=emb, in_norm=in_norm, attn=attn, attn_kda=attn_kda, attn_mla=attn_mla,
            post_norm=post_norm, mlp=mlp, layer_total=layer_total, layer_gaps=layer_gaps,
            final_norm=final_norm, fwd=fwd, fwd_other=fwd_other, lm_head=lm_head,
            cast=cast, argmax=argmax, sync_end=sync_end, wall=wall,
            closure=closure,
            moe=dict(gate=gate, sync=sync, submit=submit, load=load, load_wait=load_wait,
                     load_copy=load_copy, g_idx=g_idx, g_flat=g_flat, replay=replay,
                     shared=shared, mlp_internals=mlp_internals, mlp_py=mlp_py),
            moe_rest_legacy=mlp - gate - sync - submit - load - g_idx - g_flat - replay - shared,
        ),
        categories=dict(sync=cat["sync"], wait=cat["wait"], launch=cat["launch"],
                        python=cat["python"], sum=cat_sum, wall=wall, gap=cat_gap),
        gpu=gpu_tot,
        per_layer=[{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                   for r in per_layer],
        steps=[dict(wall_ms=r["wall_ms"], misses=r["misses"]) for r in tl.step_rows],
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # CSV: one row per layer
    cols = ["layer", "in_norm", "attn", "post_norm", "mlp", "gate", "sync", "submit",
            "load", "load_wait", "load_copy", "g_idx", "g_flat", "replay", "shared",
            "mlp_py", "residual_gap", "misses"]
    if args.events:
        cols += ["gpu_attn", "gpu_mlp", "gpu_gate", "gpu_replay", "gpu_shared", "gpu_load"]
    with open(args.csv, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in per_layer:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    # ---- print -----------------------------------------------------------
    print(f"\n== M20.1 timeline ({ns} steps, {L} layers, prompt={pname}) ==")
    print(f"  wall/step  {wall:8.2f} ms  ({1000.0/wall:.2f} tok/s)  median {res['step']['median_ms']:.1f}  "
          f"min {res['step']['min_ms']:.1f} max {res['step']['max_ms']:.1f}  "
          f"hits {res['step']['hits']:.0f} misses {res['step']['misses']:.1f}")
    print(f"  {'leaf':12s} {'ms':>8s}")
    for k, v in leaves.items():
        print(f"  {k:12s} {v:8.2f}")
    print(f"  closure residual  {closure:+.4f} ms  (|residual| < 3ms: {'PASS' if abs(closure) < 3 else 'FAIL'})")
    print("  -- MoE internals (sub of mlp) --")
    for k in ("gate", "sync", "submit", "load", "load_wait", "load_copy", "g_idx", "g_flat",
              "replay", "shared", "mlp_py"):
        print(f"  {k:12s} {locals()[k]:8.2f}")
    print("  -- four categories --")
    for k in ("sync", "wait", "launch", "python"):
        print(f"  {k:8s} {cat[k]:8.2f} ms  ({100.0*cat[k]/wall:5.1f}%)")
    print(f"  sum {cat_sum:8.2f} ms  gap vs wall {cat_gap:+.4f} ms")
    if args.events:
        print("  -- GPU event spans (ms/step; nested regions overlap) --")
        for k in ("attn", "attn_kda", "attn_mla", "mlp", "gate", "replay", "shared", "load"):
            print(f"  gpu_{k:9s} {gpu_tot[k]:8.2f}")
    print(f"[saved] {args.out}\n[csv]   {args.csv}", flush=True)


if __name__ == "__main__":
    main()
