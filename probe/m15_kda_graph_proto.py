"""M15 prototype: capture one KDA attention layer decode step in a CUDA graph.

Validates (1) fla KDA kernel + ShortConvolution step are capturable and
in-place state pointers are stable, (2) graph output equals eager output,
(3) timing gain per layer.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from llada3_rocm.stream_model import StreamingLLaDA3, TrackedCache  # noqa: E402

Q4 = r"C:/LLaDA3-ROCm/q4"
PROMPT = [678, 7706, 300, 11406, 341]
LAYER = 0


def main():
    rt = StreamingLLaDA3(layer_limit=42, q4_dir=Q4, per_layer_cache=208,
                         resident_layers=True, packed_arena=True)
    cache = TrackedCache()
    with torch.inference_mode():
        h, cache = rt.forward_step(torch.tensor([PROMPT]), cache)
        nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        for _ in range(3):
            h, cache = rt.forward_step(torch.tensor([[nxt]]), cache)
            nxt = int(torch.argmax(rt.logits(h)[0, -1].float()))
        torch.cuda.synchronize()

        layer = rt.layers[LAYER]
        attn = layer.attention
        assert layer.attention_layer_type != "attention", "pick a KDA layer"
        orig_fwd = attn.forward
        dev = rt.device

        # capture-time static buffers (state buffers are the layer's live cache tensors)
        ly = cache.layers[LAYER]
        rec = ly.keys
        convs = ly.values
        print("state", tuple(rec.shape), rec.dtype, rec.data_ptr(),
              "convs", [tuple(c.shape) for c in convs], flush=True)
        x_buf = torch.zeros((1, 1, rt.hidden_size), dtype=torch.bfloat16, device=dev)
        out_buf = torch.empty_like(x_buf)

        def step():
            o, _, _ = orig_fwd(hidden_states=x_buf, attention_mask=None,
                               past_key_value=cache, position_ids=None,
                               use_cache=True)
            out_buf.copy_(o)

        # ---- eager reference from a saved state ----
        rec0 = rec.clone(); conv0 = [c.clone() for c in convs]
        x0 = torch.randn((1, 1, rt.hidden_size), dtype=torch.bfloat16, device=dev) * 0.1
        x_buf.copy_(x0)
        with torch.no_grad():
            o_e, _, _ = orig_fwd(hidden_states=x_buf, attention_mask=None,
                                 past_key_value=cache, position_ids=None,
                                 use_cache=True)
        torch.cuda.synchronize()
        y_e = out_buf.copy_(o_e) if False else o_e.clone()
        rec_e = rec.clone(); conv_e = [c.clone() for c in convs]

        # restore
        rec.copy_(rec0)
        for c, c0 in zip(convs, conv0):
            c.copy_(c0)

        # ---- capture ----
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        # restore again (warmup mutated state)
        rec.copy_(rec0)
        for c, c0 in zip(convs, conv0):
            c.copy_(c0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        torch.cuda.synchronize()
        rec.copy_(rec0)
        for c, c0 in zip(convs, conv0):
            c.copy_(c0)
        x_buf.copy_(x0)
        g.replay()
        torch.cuda.synchronize()
        dy = (out_buf.float() - y_e.float()).abs().max().item()
        dr = (rec - rec_e).abs().max().item()
        dc = max((c.float() - ce.float()).abs().max().item() for c, ce in zip(convs, conv_e))
        print(f"graph vs eager: out maxdiff={dy:.3e} state maxdiff={dr:.3e} conv maxdiff={dc:.3e}", flush=True)

        # ---- timing ----
        with torch.inference_mode():
            # eager timing (avoid mutating state growth issues: state is same shape)
            for _ in range(5):
                orig_fwd(hidden_states=x_buf, attention_mask=None, past_key_value=cache,
                         position_ids=None, use_cache=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n = 30
            for _ in range(n):
                orig_fwd(hidden_states=x_buf, attention_mask=None, past_key_value=cache,
                         position_ids=None, use_cache=True)
            torch.cuda.synchronize()
            t_eager = (time.perf_counter() - t0) / n * 1000

            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                x_buf.copy_(x0)
                g.replay()
            torch.cuda.synchronize()
            t_graph = (time.perf_counter() - t0) / n * 1000
        print(f"per-layer wall: eager {t_eager:.3f} ms  graph {t_graph:.3f} ms  "
              f"(x35: {t_eager*35:.1f} -> {t_graph*35:.1f} ms)")


if __name__ == "__main__":
    main()
