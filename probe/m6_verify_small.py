"""M6 small-model correctness checks (6 layers: KDA 0-4 + MLA 5, dense 0-1, MoE 2-5).

Checks:
  1. preview width=1 vs AR single-step logits (should match closely; fp32 vs
     bf16-roundtrip l2norm only)
  2. verify width=16 vs step-by-step AR logits; committed cache state vs AR state
  3. greedy self-spec generation vs AR greedy tokens (token-exact)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402
from llada3_rocm import selfspec as ss  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
SHARD = r"E:/LLaDA3-ROCm/weights/hf_bf16"
NL = 6
PROMPT = [678, 7706, 300, 11406, 341, 13, 198, 32]


def build():
    rt = StreamingLLaDA3(shard_dir=SHARD, layer_limit=NL, q4_dir=Q4,
                         per_layer_cache=32, expert_cache=64,
                         resident_layers=True, packed_arena=True)
    return rt


@torch.inference_mode()
def ar_steps(rt, cache, tokens):
    """Feed tokens one by one via the AR path; return list of logits [V]."""
    outs = []
    for t in tokens:
        h, cache = rt.forward_step(torch.tensor([[int(t)]]), cache)
        outs.append(rt.logits(h).float()[0, 0])
    return outs


def main():
    rt = build()
    print("layers", rt.num_layers, [l.attention_layer_type for l in rt.layers], flush=True)

    # ---------- 1. preview width=1 vs AR ----------
    cache_ar = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT]), cache_ar)  # full prompt -> logits for next
    h_ar_tail = rt.logits(rt.model(torch.tensor([PROMPT[-1:]]), past_key_values=cache_ar,
                                   use_cache=True).last_hidden_state) if False else None
    # logits after full prompt: redo without the extra step
    cache_full = TrackedCache()
    h_full, cache_full = rt.forward_step(torch.tensor([PROMPT]), cache_full)
    # need logits at last position: forward_step returns hidden [1, L, H]
    # -> but we want the last-position logits; easier: prefill prompt[:-1], AR 1 token
    c_pre = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c_pre)
    ar_next = ar_steps(rt, c_pre, [PROMPT[-1]])[0]  # AR logits after full prompt

    c_pv = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c_pv)
    ph = ss.preview_forward(rt, c_pv, PROMPT[-1], width=1, cap=16)
    pv_next = rt.logits(ph).float()[0, 0]
    d_pv = (pv_next - ar_next).abs()
    print(f"[1] preview(w=1) vs AR: maxdiff={d_pv.max().item():.5f} "
          f"top1_same={pv_next.argmax().item() == ar_next.argmax().item()} "
          f"top1={ar_next.argmax().item()}", flush=True)

    # ---------- 2. verify width=16 vs stepwise AR ----------
    # build 16 tokens: pending + 15 AR greedy tokens (via AR steps)
    c_seq = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c_seq)
    seq_tokens = [PROMPT[-1]]
    logits_seq = []
    for _ in range(15):
        h, c_seq = rt.forward_step(torch.tensor([[seq_tokens[-1]]]), c_seq)
        lg = rt.logits(h).float()[0, 0]
        logits_seq.append(lg)
        seq_tokens.append(int(lg.argmax().item()))
    # now seq_tokens has 16 tokens; logits_seq[i] = AR target logits for position i
    # (input seq_tokens[i] -> predicts seq_tokens[i+1]); AR input prefix was PROMPT[:-1]
    c_v = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c_v)
    vh, state = ss.verify_forward(rt, c_v, torch.tensor([seq_tokens]), width=16)
    v_logits = rt.logits(vh).float()[0]  # [16, V]
    maxd = max(float((v_logits[i] - logits_seq[i]).abs().max()) for i in range(15))
    top1 = sum(int(v_logits[i].argmax()) == int(logits_seq[i].argmax()) for i in range(15))
    print(f"[2] verify(16) vs AR steps: maxdiff={maxd:.5f} top1_match={top1}/15", flush=True)

    # cache state after commit k=6 vs AR after feeding PROMPT[:-1]+seq[:6]
    k = 6
    c_v2 = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c_v2)
    vh2, state2 = ss.verify_forward(rt, c_v2, torch.tensor([seq_tokens]), width=16)
    ss.commit_verify(c_v2, state2, k)
    c_ar2 = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c_ar2)
    rt.forward_step(torch.tensor([seq_tokens[:k]]), c_ar2)
    # compare KDA states
    kda_err = 0.0
    mla_err = 0.0
    for i, lay in enumerate(rt.layers):
        if lay.attention_layer_type == "attention":
            a = c_v2.layers[i].keys.float()
            b = c_ar2.layers[i].keys.float()
            mla_err = max(mla_err, float((a - b).abs().max()) if a.shape == b.shape else 999.0)
            av = c_v2.layers[i].values.float()
            bv = c_ar2.layers[i].values.float()
            mla_err = max(mla_err, float((av - bv).abs().max()) if av.shape == bv.shape else 999.0)
        else:
            a = c_v2.layers[i].keys.float()
            b = c_ar2.layers[i].keys.float()
            kda_err = max(kda_err, float((a - b).abs().max()) if a.shape == b.shape else 999.0)
            for ca, cb in zip(c_v2.layers[i].values, c_ar2.layers[i].values):
                kda_err = max(kda_err, float((ca.float() - cb.float()).abs().max())
                              if ca.shape == cb.shape else 999.0)
    print(f"[2b] committed cache (k={k}) vs AR: seen {c_v2.seen} vs {c_ar2.seen} "
          f"kda_maxdiff={kda_err:.6f} mla_maxdiff={mla_err:.6f}", flush=True)

    # continuation check: next logits after committed cache vs AR
    nxt = 42
    h1, _ = rt.forward_step(torch.tensor([[nxt]]), c_v2)
    h2, _ = rt.forward_step(torch.tensor([[nxt]]), c_ar2)
    l1 = rt.logits(h1).float()[0, 0]
    l2 = rt.logits(h2).float()[0, 0]
    print(f"[2c] next-step after commit: maxdiff={float((l1 - l2).abs().max()):.5f} "
          f"top1_same={int(l1.argmax()) == int(l2.argmax())}", flush=True)

    # ---------- 3. greedy self-spec vs AR greedy ----------
    from llada3_rocm.stream_model import greedy_generate
    NEW = 16
    c_ar = TrackedCache()
    ids = torch.tensor([PROMPT])
    h, c_ar = rt.forward_step(torch.tensor([PROMPT[:-1]]), c_ar)
    out_ar = list(PROMPT)
    lg_list = []
    cur = PROMPT[-1]
    c_ar = TrackedCache()
    rt.forward_step(torch.tensor([PROMPT[:-1]]), c_ar)
    # AR greedy continuation
    ar_emit = []
    hidden, c_ar = rt.forward_step(torch.tensor([[PROMPT[-1]]]), c_ar)
    lg = rt.logits(hidden).float()[0, 0]
    for _ in range(NEW):
        nxt = int(lg.argmax())
        ar_emit.append(nxt)
        hidden, c_ar = rt.forward_step(torch.tensor([[nxt]]), c_ar)
        lg = rt.logits(hidden).float()[0, 0]
    print("AR greedy  :", ar_emit, flush=True)

    self_spec_generate = ss.self_spec_generate
    em_ss, st = self_spec_generate(rt, PROMPT, new_tokens=NEW, width=16, cap=16, greedy=True)
    print("self-spec  :", em_ss, flush=True)
    print("stats      :", st, flush=True)
    print("[3] greedy equal:", em_ss == ar_emit, flush=True)


if __name__ == "__main__":
    main()
