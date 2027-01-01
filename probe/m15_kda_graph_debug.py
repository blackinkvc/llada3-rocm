"""M15 debug: compare KDA layer graph wrapper vs eager forward step-by-step."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]
LAYER = 0


@torch.inference_mode()
def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    cache = TrackedCache()
    h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
    st = rt._kda_g[LAYER]
    orig = st["orig"]
    ly = cache.layers[LAYER]
    print("cache conv dtypes:", [v.dtype for v in ly.values],
          "static conv dtypes:", [c.dtype for c in st["convs"]],
          "keys dtype:", ly.keys.dtype, flush=True)

    torch.manual_seed(0)
    xs = [torch.randn((1, 1, rt.hidden_size), dtype=torch.bfloat16, device=rt.device) * 0.5
          for _ in range(3)]

    # ---- reference eager run (3 steps), recording states/outputs ----
    keys0 = ly.keys.clone()
    vals0 = [v.clone() for v in ly.values]
    e_outs, e_keys, e_vals = [], [], []
    for x in xs:
        o, _, _ = orig(hidden_states=x, attention_mask=None,
                       past_key_value=cache, position_ids=None, use_cache=True)
        e_outs.append(o.clone())
        e_keys.append(ly.keys.clone())
        e_vals.append([v.clone() for v in ly.values])
    print("after eager keys is original?", ly.keys is not None,
          "ptr changed:", ly.keys.data_ptr() != keys0.data_ptr())

    # ---- graph wrapped run (3 steps) from the same initial state ----
    ly.keys = keys0.clone()
    ly.values = tuple(v.clone() for v in vals0)
    g_outs, g_keys, g_vals = [], [], []
    for x in xs:
        o, _, _ = rt.layers[LAYER].attention.forward(
            hidden_states=x, attention_mask=None, past_key_value=cache,
            position_ids=None, use_cache=True)
        g_outs.append(o.clone())
        g_keys.append(ly.keys.clone())
        g_vals.append([v.clone() for v in ly.values])

    for i in range(len(xs)):
        dy = (g_outs[i].float() - e_outs[i].float()).abs().max().item()
        dk = (g_keys[i] - e_keys[i]).abs().max().item()
        dv = max((a.float() - b.float()).abs().max().item()
                 for a, b in zip(g_vals[i], e_vals[i]))
        print(f"step {i}: out maxdiff={dy:.3e} key maxdiff={dk:.3e} conv maxdiff={dv:.3e}")
    print("eager conv[0][0,0,:6]:", e_vals[0][0][0, 0, :6].tolist())
    print("graph conv[0][0,0,:6]:", g_vals[0][0][0, 0, :6].tolist())


if __name__ == "__main__":
    main()
