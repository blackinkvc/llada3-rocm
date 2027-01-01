"""M7 OpenAI-compatible server tests (pure python / no weights needed)."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request

import pytest

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

META_DIR = os.environ.get("LLADA3_META_DIR", r"E:/LLaDA3-ROCm/weights/meta")

from llada3_rocm import server as S  # noqa: E402


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
def test_pick_token_greedy():
    lg = torch.tensor([0.1, 3.0, 1.0, 2.0])
    assert S.pick_token(lg, temperature=0.0) == 1
    assert S.pick_token(lg, temperature=1.0, top_k=1) == 1
    # top_k=1 is greedy regardless of temperature
    for _ in range(5):
        assert S.pick_token(lg, temperature=2.0, top_k=1) == 1


def test_pick_token_top_k_masks_outside():
    lg = torch.tensor([5.0, 4.0, 0.0, -10.0])
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    seen = {S.pick_token(lg, temperature=1.0, top_k=2, top_p=1.0, generator=g)
            for _ in range(200)}
    assert seen <= {0, 1}
    assert seen == {0, 1}


def test_pick_token_top_p_keeps_top():
    lg = torch.tensor([10.0, 0.0, 0.0, 0.0])
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    # top-1 prob already ~0.99995 > top_p=0.9 -> always token 0
    assert all(S.pick_token(lg, temperature=1.0, top_k=0, top_p=0.9, generator=g) == 0
               for _ in range(20))


# --------------------------------------------------------------------------
# thinking split + streaming text
# --------------------------------------------------------------------------
def test_split_thinking_cases():
    assert S.split_thinking("abc", False) == ("", "abc", True)
    # before the closing tag everything is reasoning, content still empty
    r, c, seen = S.split_thinking("reasoning so far", True)
    assert (r, c, seen) == ("reasoning so far", "", False)
    r, c, seen = S.split_thinking("reasoning here</think>answer", True)
    assert (r, c, seen) == ("reasoning here", "answer", True)
    # partial tag at the end is held back (never leaks as text)
    r, c, seen = S.split_thinking("abc<", True)
    assert (r, c, seen) == ("abc", "", False)
    r, c, seen = S.split_thinking("abc</th", True)
    assert (r, c, seen) == ("abc", "", False)


def test_stop_cut_and_safe_len():
    stops = ["STOP", "END"]
    assert S.stop_cut("hello STOP world END", stops) == 6
    assert S.stop_cut("hello world", stops) is None
    assert S.safe_len("hello ST", stops) == 6  # holds back "ST"
    assert S.safe_len("hello SX", stops) == 8
    assert S.safe_len("hello ", stops) == 6


class _CharTok:
    """Toy tokenizer: one token per character (ids are ord values)."""

    def __init__(self):
        self.ids = []

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_text_streamer_deltas_and_stop():
    tok = _CharTok()
    st = S.TextStreamer(tok, thinking=True, stop_strings=["STOP"])
    out = []
    for ch in "reason end</think>goodbyST":
        out.extend(st.push(ord(ch)))
    r = "".join(d["reasoning"] for d in out)
    c = "".join(d["content"] for d in out)
    assert r == "reason end"
    assert c == "goodby"          # "ST" held back as a possible stop prefix
    assert st.done_reason is None
    for ch in "OP trailing":
        out.extend(st.push(ord(ch)))
    c = "".join(d["content"] for d in out)
    assert st.done_reason == "stop"
    assert c == "goodby"


def test_text_streamer_full_accepts_all():
    tok = _CharTok()
    st = S.TextStreamer(tok, thinking=False)
    text = "hello world"
    deltas = []
    for ch in text:
        deltas.extend(st.push(ord(ch)))
    assert "".join(d["content"] for d in deltas) == text
    assert st.done_reason is None


# --------------------------------------------------------------------------
# chat template
# --------------------------------------------------------------------------
def _have_meta():
    return os.path.exists(os.path.join(META_DIR, "chat_template.jinja"))


@pytest.mark.skipif(not _have_meta(), reason="meta chat_template.jinja missing")
def test_render_prompt_thinking_toggle():
    tmpl = S.load_chat_template(META_DIR)
    msgs = [{"role": "user", "content": "hi"}]
    s_off = S.render_prompt(tmpl, msgs, enable_thinking=False)
    s_on = S.render_prompt(tmpl, msgs, enable_thinking=True)
    assert s_off.endswith(S.THINK_TAG)
    # thinking on: prompt ends with the OPENING tag (closing tag minus the slash)
    assert s_on.endswith("<role>ASSISTANT</role>" + "\n" + S.THINK_TAG.replace("/", ""))
    assert "detailed thinking off" in s_off and "detailed thinking on" in s_on


@pytest.mark.skipif(not _have_meta(), reason="meta chat_template.jinja missing")
def test_render_prompt_multiturn_and_roles():
    tmpl = S.load_chat_template(META_DIR)
    msgs = [
        {"role": "developer", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "1+1?"}]},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "and +1?"},
    ]
    s = S.render_prompt(tmpl, msgs, enable_thinking=False)
    assert "be brief" in s and "1+1?" in s and "and +1?" in s
    assert s.count("<|role_end|>") >= 4
    with pytest.raises(ValueError):
        S.render_prompt(tmpl, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]}])


# --------------------------------------------------------------------------
# HTTP contract with a fake engine
# --------------------------------------------------------------------------
class _FakeEngine:
    def __init__(self, deltas=("Hello", " world"), reasoning=("think ", "first")):
        self.model_name = "llada3-air"
        self.engine = "ar"
        self.created = 1700000000
        self.lock = threading.Lock()
        self.deltas = list(deltas)
        self.reasoning = list(reasoning)
        self.calls = []

    def stream_chat(self, messages, *, abort=None, **params):
        self.calls.append({"messages": messages, "params": params})
        for r in self.reasoning:
            yield {"type": "delta", "reasoning": r, "content": ""}
        for i, c in enumerate(self.deltas):
            if abort is not None and abort.is_set():
                break
            yield {"type": "delta", "reasoning": "", "content": c}
        yield {"type": "finish", "reason": "stop", "prompt_tokens": 7,
               "completion_tokens": len(self.deltas), "tpf": None,
               "engine": "ar"}


@pytest.fixture()
def fake_server():
    eng = _FakeEngine()
    srv = S.make_server(eng, "127.0.0.1", 0, quiet=True)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    port = srv.server_address[1]
    yield f"http://127.0.0.1:{port}", eng
    srv.shutdown()
    srv.server_close()
    th.join(timeout=2)


def _post(url, obj):
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=10)


def test_http_models_health(fake_server):
    base, _ = fake_server
    with urllib.request.urlopen(base + "/health", timeout=5) as r:
        assert json.load(r)["status"] == "ok"
    with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
        d = json.load(r)
    assert d["object"] == "list"
    assert d["data"][0]["id"] == "llada3-air"


def test_http_chat_nonstream(fake_server):
    base, eng = fake_server
    body = {"model": "llada3-air", "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0, "max_tokens": 16}
    with _post(base + "/v1/chat/completions", body) as r:
        d = json.load(r)
    assert d["object"] == "chat.completion"
    assert d["choices"][0]["message"]["content"] == "Hello world"
    assert d["choices"][0]["message"]["reasoning_content"] == "think first"
    assert d["choices"][0]["finish_reason"] == "stop"
    assert d["usage"]["prompt_tokens"] == 7
    assert d["usage"]["total_tokens"] == 7 + 2
    # engine got the parsed params
    assert eng.calls[0]["params"]["max_tokens"] == 16
    assert eng.calls[0]["params"]["temperature"] == 0.0


def test_http_chat_stream_sse(fake_server):
    base, _ = fake_server
    body = {"model": "llada3-air", "messages": [{"role": "user", "content": "hi"}],
            "stream": True, "stream_options": {"include_usage": True}}
    with _post(base + "/v1/chat/completions", body) as r:
        assert r.status == 200
        assert "text/event-stream" in r.headers["Content-Type"]
        raw = r.read().decode("utf-8")
    events = []
    done = False
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        assert block.startswith("data: "), block
        payload = block[len("data: "):]
        if payload == "[DONE]":
            done = True
            continue
        events.append(json.loads(payload))
    assert done
    reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "")
                        for e in events if e["choices"])
    content = "".join(e["choices"][0]["delta"].get("content", "")
                      for e in events if e["choices"])
    assert reasoning == "think first"
    assert content == "Hello world"
    fin = [e for e in events if e["choices"] and e["choices"][0]["finish_reason"]]
    assert fin and fin[0]["choices"][0]["finish_reason"] == "stop"
    assert fin[0]["usage"]["completion_tokens"] == 2
    # include_usage -> extra chunk with empty choices
    assert any(not e["choices"] and "usage" in e for e in events)
    assert all(e["object"] == "chat.completion.chunk" for e in events)


def test_http_errors(fake_server):
    base, _ = fake_server
    for body, code in (
        ({"messages": []}, 400),
        ({"messages": [{"role": "user", "content": "hi"}], "n": 2}, 400),
        ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": -1}, 400),
    ):
        with pytest.raises(urllib.error.HTTPError) as ei:
            _post(base + "/v1/chat/completions", body)
        assert ei.value.code == code
        err = json.load(ei.value)
        assert "error" in err and err["error"]["message"]
    req = urllib.request.Request(base + "/v1/does-not-exist")
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req, timeout=5)
    assert ei.value.code == 404
