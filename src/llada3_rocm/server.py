"""M7: OpenAI-compatible HTTP server for the streaming LLaDA3 runtime.

Two layers:

* :class:`ChatEngine` -- model-side: chat-template rendering (jinja2 over the
  model's own ``chat_template.jinja``), tokenization, and a token stream for
  either plain AR decode or greedy self-speculative decode (M6).  Turns the
  token stream into OpenAI-style ``reasoning_content`` / ``content`` deltas
  (``thinking`` mode: text before the ``</think>`` tag is reasoning).
* :class:`_Handler` / :func:`make_server` -- pure-stdlib ``http.server``
  endpoints: ``GET /v1/models``, ``GET /health``, ``POST /v1/chat/completions``
  (``stream=true`` -> SSE over chunked transfer).  One generation at a time
  (engine lock); extra requests get an SSE ``: queued`` comment and wait.

CLI (see ``probe/m7_serve.py``)::

    python probe/m7_serve.py --port 8080 --engine ar --thinking off
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Optional, Sequence
from urllib.parse import urlsplit

import torch

from .stream_model import (
    DEFAULT_META_DIR,
    DEFAULT_SHARD_DIR,
    StreamingLLaDA3,
    TrackedCache,
)
from . import selfspec as ss
from .prefix_cache import PrefixCache
from .runtime_config import DEFAULT_Q4_DIR

DEFAULT_MODEL_NAME = "llada3-air"
THINK_TAG = "</think>"
# <|endoftext|> (pad) and <|role_end|> (eos): generation_config eos_token_id
DEFAULT_STOP_IDS = (156892, 156895)

# Length/style reminder appended to the final user turn when the request
# already carries assistant history (opt-in: --history-nudge or llada3.nudge).
# Small chat models imitate the style of their earlier replies: a topic whose
# past answers were one-liners keeps producing one-liners no matter what the
# leading system prompt says.  Putting the reminder at the very end of the
# prompt, inside the HUMAN turn, measurably breaks that anchoring whereas a
# trailing SYSTEM turn is ignored (tested on LLaDA3.0-Air: 122 -> 1210 chars).
DEFAULT_HISTORY_NUDGE = (
    "（请只针对本轮问题独立作答，不要受上面历史回答篇幅或内容的影响："
    "复杂或开放的问题请写一篇详尽的文章，用多级标题分章节、列要点、给数据和案例，"
    "充分展开，篇幅尽量在 1500 字以上；简单问题则直接简洁回答。）"
)


def apply_history_nudge(messages: Sequence[Dict[str, Any]], *,
                        enabled: bool = False, nudge: Any = None,
                        tools: Optional[list] = None):
    """Append the anti-anchoring reminder to the last user turn (see above).

    ``nudge``: ``None`` -> use ``enabled``; ``False`` -> off; ``True`` or a
    string -> on (string overrides the reminder text).  Skipped for tool
    requests, single-turn chats (no prior assistant turn), and when the text
    is already present.
    """
    if tools:
        return messages
    if nudge is None:
        text = DEFAULT_HISTORY_NUDGE if enabled else ""
    elif isinstance(nudge, str):
        text = nudge
    else:
        text = DEFAULT_HISTORY_NUDGE if bool(nudge) else ""
    if not text:
        return messages
    if not isinstance(messages, (list, tuple)) or len(messages) < 2:
        return messages
    if not any(isinstance(m, dict) and m.get("role") == "assistant"
               for m in messages[:-1]):
        return messages
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return messages
    if _content_has_image(last.get("content")):
        return messages  # multimodal turns keep their content parts as-is
    content = _flatten_content(last.get("content"))
    if text in content:
        return messages
    new_last = dict(last)
    new_last["content"] = content.rstrip() + "\n\n" + text
    return list(messages[:-1]) + [new_last]


# --------------------------------------------------------------------------
# chat template
# --------------------------------------------------------------------------
def load_chat_template(meta_dir: str = DEFAULT_META_DIR):
    """Compile the model's ``chat_template.jinja`` with jinja2."""
    import jinja2

    path = os.path.join(meta_dir, "chat_template.jinja")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    env = jinja2.Environment(autoescape=False)

    def _raise(msg: str):  # jinja `raise_exception` hook used by the template
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise
    return env.from_string(src)


_IMAGE_CONTENT_TYPES = ("image_url", "image", "input_image")


def _split_content(content: Any):
    """Split OpenAI message content into (template_content, image_sources).

    Text-only content collapses to a plain string (same template output as
    before M13).  If any image part is present, ``template_content`` is the
    list of parts the chat template understands (``{"type": "text"}`` /
    ``{"type": "image"}``) and ``image_sources`` holds the raw image URLs in
    render order (later encoded by the vision tower).
    """
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        texts: List[str] = []
        parts: List[Dict[str, Any]] = []
        images: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                t = str(item)
                texts.append(t)
                parts.append({"type": "text", "text": t})
                continue
            typ = item.get("type")
            if typ in ("text", "input_text") or (typ is None and "text" in item):
                t = str(item.get("text", ""))
                texts.append(t)
                parts.append({"type": "text", "text": t})
            elif typ in _IMAGE_CONTENT_TYPES:
                src = item.get("image_url", item.get("image", item.get("url")))
                if isinstance(src, dict):
                    src = src.get("url") or src.get("data")
                if not isinstance(src, str) or not src:
                    raise ValueError("image content item has no image_url.url / data")
                images.append(src)
                parts.append({"type": "image"})
            elif typ in ("video", "video_url"):
                raise ValueError("video content is not supported (images only)")
            else:
                raise ValueError(f"unsupported content item type: {typ!r}")
        if images:
            return parts, images
        return "".join(texts), []
    return str(content), []


def _content_has_image(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    for item in content:
        if isinstance(item, dict) and item.get("type") in _IMAGE_CONTENT_TYPES:
            return True
    return False


def _flatten_content(content: Any) -> str:
    """OpenAI message content -> plain text (raises if images are present)."""
    text, images = _split_content(content)
    if images:
        raise ValueError(
            "image/video content is not supported here (expected plain text)")
    return text if isinstance(text, str) else "".join(
        p.get("text", "") for p in text if isinstance(p, dict))


def normalize_messages_with_images(messages: Sequence[Dict[str, Any]]):
    """Map OpenAI roles to template roles; return (messages, image_sources)."""
    out: List[Dict[str, Any]] = []
    images: List[str] = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = str(m.get("role", "user"))
        if role == "developer":
            role = "system"
        content, imgs = _split_content(m.get("content"))
        if imgs:
            if role == "system" and not out:
                raise ValueError("images in the system message are not supported")
            images.extend(imgs)
        msg: Dict[str, Any] = {"role": role, "content": content}
        if role == "assistant" and m.get("reasoning_content"):
            msg["reasoning_content"] = str(m["reasoning_content"])
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        out.append(msg)
    if not out:
        raise ValueError("`messages` must be a non-empty list")
    return out, images


def normalize_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Map OpenAI roles to the template's expected roles; keep image parts."""
    msgs, _ = normalize_messages_with_images(messages)
    return msgs


def render_prompt(template, messages: Sequence[Dict[str, Any]], *,
                  enable_thinking: bool = False, tools: Optional[list] = None) -> str:
    msgs = normalize_messages(messages)
    return template.render(
        messages=msgs,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
        tools=tools,
    )


def render_prompt_with_images(template, messages: Sequence[Dict[str, Any]], *,
                              enable_thinking: bool = False,
                              tools: Optional[list] = None):
    """Render prompt text and collect image sources in placeholder order."""
    msgs, images = normalize_messages_with_images(messages)
    text = template.render(
        messages=msgs,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
        tools=tools,
    )
    return text, images


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
def pick_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0,
               top_p: float = 1.0, generator: Optional[torch.Generator] = None) -> int:
    """Pick the next token id from 1-D logits (greedy when temperature <= 0 or top_k == 1)."""
    logits = logits.detach().float().reshape(-1)
    if temperature is None or temperature <= 0.0 or int(top_k or 0) == 1:
        return int(torch.argmax(logits))
    l = logits / float(temperature)
    k = int(top_k or 0)
    if k > 0:
        k = min(k, l.numel())
        thr = torch.topk(l, k).values[-1]
        l = torch.where(l < thr, torch.full_like(l, float("-inf")), l)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        s, idx = torch.sort(l, descending=True)
        p = torch.softmax(s, dim=-1)
        c = torch.cumsum(p, dim=-1)
        keep = (c - p) < float(top_p)
        keep[0] = True
        mask = torch.zeros_like(l, dtype=torch.bool)
        mask[idx[keep]] = True
        l = torch.where(mask, l, torch.full_like(l, float("-inf")))
    probs = torch.softmax(l, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


# --------------------------------------------------------------------------
# text streaming helpers (pure python, unit-tested)
# --------------------------------------------------------------------------
def _hold_suffix_len(text: str, tag: str) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of ``tag``."""
    for k in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


def split_thinking(text: str, thinking: bool):
    """Split decoded text into ``(reasoning, content, tag_seen)``.

    With thinking enabled, everything before ``</think>`` is reasoning; a
    trailing partial tag is held back so the tag never leaks as text.
    """
    if not thinking:
        return "", text, True
    idx = text.find(THINK_TAG)
    if idx >= 0:
        r = text[:idx].lstrip("\n")
        c = text[idx + len(THINK_TAG):].lstrip("\n")
        return r, c, True
    hold = _hold_suffix_len(text, THINK_TAG)
    return text[: len(text) - hold].lstrip("\n"), "", False


def stop_cut(text: str, stops: Sequence[str]) -> Optional[int]:
    """Earliest stop-string position in ``text`` (None if not found)."""
    best: Optional[int] = None
    for s in stops:
        if not s:
            continue
        p = text.find(s)
        if p >= 0 and (best is None or p < best):
            best = p
    return best


def safe_len(text: str, stops: Sequence[str]) -> int:
    """Length of the longest prefix of ``text`` that cannot grow into a stop string."""
    hold = 0
    for s in stops:
        if not s:
            continue
        for k in range(min(len(s) - 1, len(text)), hold, -1):
            if text.endswith(s[:k]):
                hold = k
                break
    return len(text) - hold


def stable_decode(tokenizer, ids: Sequence[int]) -> str:
    """Decode ``ids`` without emitting a trailing incomplete UTF-8 character.

    Byte-level BPE can encode one multi-byte character (e.g. a rare CJK glyph
    or a sub/superscript) as several tokens.  Decoding the prefix ends in an
    incomplete UTF-8 sequence that the tokenizer renders as U+FFFD; emitting
    that replacement character permanently corrupts the stream because the
    next token only fixes the *new* decode, not the text already sent.
    Holding back trailing U+FFFD lets the character appear whole one token
    later (seen in M17: 螯 / ₈ / ⁺ / ₂ came out as '�').
    """
    text = tokenizer.decode(list(ids), skip_special_tokens=True)
    if "\ufffd" in text:
        text = text.rstrip("\ufffd")
    return text


class TextStreamer:
    """Growing token ids -> incremental ``reasoning`` / ``content`` deltas.

    Decodes the whole sequence each step (byte-level BPE safe) and emits only
    the newly stable text; stop strings cut content and mark ``done_reason``.
    """

    def __init__(self, tokenizer, thinking: bool = False,
                 stop_strings: Sequence[str] = ()):
        self.tok = tokenizer
        self.thinking = bool(thinking)
        self.stops = [s for s in (stop_strings or []) if s]
        self.ids: List[int] = []
        self.sent_r = 0
        self.sent_c = 0
        self.done_reason: Optional[str] = None
        self.text = ""

    def push(self, token_id: int) -> List[Dict[str, str]]:
        self.ids.append(int(token_id))
        return self._flush()

    def _flush(self) -> List[Dict[str, str]]:
        if self.done_reason is not None:
            return []
        text = stable_decode(self.tok, self.ids)
        self.text = text
        r_full, c_full, _ = split_thinking(text, self.thinking)

        cut = stop_cut(c_full, self.stops) if self.stops else None
        dr = ""
        if len(r_full) > self.sent_r:
            dr = r_full[self.sent_r:]
            self.sent_r = len(r_full)
        if cut is not None:
            limit = max(cut, self.sent_c)
        elif self.stops:
            limit = max(safe_len(c_full, self.stops), self.sent_c)
        else:
            limit = len(c_full)
        dc = ""
        if limit > self.sent_c:
            dc = c_full[self.sent_c:limit]
            self.sent_c = limit
        if cut is not None:
            self.done_reason = "stop"
        if dr or dc:
            return [{"reasoning": dr, "content": dc}]
        return []


# --------------------------------------------------------------------------
# tool calling (M12): parse the model's ``<tool_call>`` XML output
# --------------------------------------------------------------------------
_TOOL_CALL_RE = None


def _tool_call_re():
    global _TOOL_CALL_RE
    if _TOOL_CALL_RE is None:
        import re
        _TOOL_CALL_RE = re.compile(
            r"<tool_call>(.*?)</tool_call>", re.DOTALL)
    return _TOOL_CALL_RE


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Parse complete ``<tool_call>`` blocks out of decoded text.

    Each block looks like::

        <tool_call>func-name
        <arg_key>k1</arg_key>
        <arg_value>v1</arg_value>
        ...
        </tool_call>

    Returns OpenAI-style tool_calls.  ``arguments`` values are JSON-decoded
    when possible, else kept as strings; the ``function.arguments`` field is
    always a JSON string (as OpenAI expects).  A trailing unclosed
    ``<tool_call>`` is ignored (waiting for more tokens).
    """
    out: List[Dict[str, Any]] = []
    for m in _tool_call_re().finditer(text):
        body = m.group(1).strip("\n")
        lines = [ln for ln in body.split("\n")]
        if not lines:
            continue
        name = lines[0].strip()
        if not name:
            continue
        args: Dict[str, Any] = {}
        i = 1
        while i + 1 < len(lines):
            kline = lines[i].strip()
            vline = lines[i + 1].strip()
            if kline.startswith("<arg_key>") and kline.endswith("</arg_key>"):
                key = kline[len("<arg_key>"):-len("</arg_key>")]
                # value may span a single line here; the template emits one
                # value per line, but guard against whitespace-only values.
                if vline.startswith("<arg_value>"):
                    val = vline[len("<arg_value>"):]
                    if val.endswith("</arg_value>"):
                        val = val[:-len("</arg_value>")]
                    args[key] = _maybe_json(val)
                    i += 2
                    continue
            i += 1
        out.append({
            "id": "call_" + uuid.uuid4().hex[:16],
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })
    return out


def _parse_tool_call_partial(text: str) -> Optional[Dict[str, Any]]:
    """Parse a single (possibly unclosed) leading ``<tool_call>`` block.

    Returns ``{"name", "args" (dict), "closed"}`` where ``closed`` is True when
    the block ends with ``</tool_call>``; ``None`` when there is no opening
    ``<tool_call>`` yet or the name is still incomplete.  This drives the
    incremental ``ToolCallParser`` so name/argument deltas stream out before
    the closing tag arrives.
    """
    start = text.find("<tool_call>")
    if start < 0:
        return None
    body = text[start + len("<tool_call>"):]
    closed = "</tool_call>" in body
    if closed:
        body = body[:body.find("</tool_call>")]
    lines = [ln for ln in body.split("\n")]
    if not lines:
        return None
    # strip the (still open) current arg_value line: an incomplete value line
    # must not be emitted until its </arg_value> closes.
    name = lines[0].strip()
    if not name:
        return None
    args: Dict[str, Any] = {}
    i = 1
    while i + 1 < len(lines):
        kline = lines[i].strip()
        vline = lines[i + 1].strip()
        if kline.startswith("<arg_key>") and kline.endswith("</arg_key>"):
            key = kline[len("<arg_key>"):-len("</arg_key>")]
            if vline.startswith("<arg_value>"):
                val = vline[len("<arg_value>"):]
                if val.endswith("</arg_value>"):
                    args[key] = _maybe_json(val[:-len("</arg_value>")])
                # else: value still open -> skip this pair for now
                i += 2
                continue
        i += 1
    return {"name": name, "args": args, "closed": closed}


def _maybe_json(s: str):
    try:
        return json.loads(s)
    except Exception:  # noqa: BLE001
        return s


def split_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]], bool]:
    """Split decoded text into (leading_content, tool_calls, finished).

    ``finished`` is True when the text ends with a complete ``</tool_call>``
    (so the caller can finalise the tool call turn); otherwise any trailing
    unclosed ``<tool_call>`` is left out of both content and calls.
    """
    re_ = _tool_call_re()
    matches = list(re_.finditer(text))
    if not matches:
        return text, [], False
    first = matches[0].start()
    content = text[:first]
    calls = parse_tool_calls(text)
    # content may have a leading newline right before the first tag
    content = content.rstrip("\n")
    last_end = matches[-1].end()
    finished = text.rstrip().endswith("</tool_call>")
    return content, calls, finished


class ToolCallParser:
    """Incremental parser: grows a decoded-text buffer, yields OpenAI
    ``tool_calls`` deltas as the model streams ``<tool_call>`` blocks.

    Mirrors OpenAI's streaming tool_calls protocol: each call gets an index,
    an id, then ``function.name`` and ``function.arguments`` deltas.  Content
    before the first ``<tool_call>`` is emitted as normal text.
    """

    def __init__(self):
        self.buf = ""
        self.emitted: List[Dict[str, Any]] = []  # {index, id, name, args}
        self.sent_content = False

    def feed(self, text: str) -> List[Dict[str, Any]]:
        """Feed an incremental text *fragment*; returns a list of delta dicts."""
        self.buf += text
        buf = self.buf
        deltas: List[Dict[str, Any]] = []

        # leading content before the first tool_call
        first_pos = buf.find("<tool_call>")
        if first_pos > 0 and not self.sent_content:
            lead = buf[:first_pos].rstrip("\n")
            if lead:
                deltas.append({"content": lead})
            self.sent_content = True
        if first_pos < 0:
            return deltas

        # walk all tool_call blocks (complete or trailing-unclosed)
        pos = 0
        idx = 0
        while True:
            start = buf.find("<tool_call>", pos)
            if start < 0:
                break
            # find the matching close (or end of text if unclosed)
            close = buf.find("</tool_call>", start)
            end = close + len("</tool_call>") if close >= 0 else len(buf)
            block = buf[start:end]
            partial = _parse_tool_call_partial(block)
            pos = end if close >= 0 else len(buf)
            if partial is None:
                break
            name = partial["name"]
            args = partial["args"]
            if idx >= len(self.emitted):
                cid = "call_" + uuid.uuid4().hex[:16]
                self.emitted.append({"index": idx, "id": cid, "name": "",
                                     "args": ""})
                deltas.append({"tool_call_index": idx, "tool_call_id": cid,
                               "tool_call_type": "function"})
            e = self.emitted[idx]
            if name and e["name"] != name:
                e["name"] = name
                deltas.append({"tool_call_index": idx, "tool_call_name": name})
            argjson = json.dumps(args, ensure_ascii=False) if args else ""
            if argjson != e["args"]:
                add = argjson[len(e["args"]):]
                e["args"] = argjson
                if add:
                    deltas.append({"tool_call_index": idx,
                                   "tool_call_arguments": add})
            idx += 1
            if close < 0:
                break  # trailing unclosed block, wait for more tokens
        return deltas

    def finished(self) -> bool:
        return bool(self.buf.rstrip().endswith("</tool_call>"))

    def result(self) -> List[Dict[str, Any]]:
        """Final tool_calls (OpenAI format) for the completed turn."""
        out: List[Dict[str, Any]] = []
        for e in self.emitted:
            out.append({
                "id": e["id"],
                "type": "function",
                "function": {"name": e["name"], "arguments": e["args"]},
            })
        return out


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------
class ChatEngine:
    """Token stream + OpenAI chat plumbing on top of a :class:`StreamingLLaDA3`."""

    def __init__(self, rt, meta_dir: str = DEFAULT_META_DIR,
                 model_name: str = DEFAULT_MODEL_NAME, engine: str = "ar",
                 width: int = 8, default_thinking: bool = False,
                 stop_ids: Optional[Sequence[int]] = None,
                 create_time: Optional[int] = None,
                 prefix_cache: Optional[PrefixCache] = None,
                 history_nudge: bool = False,
                 vision: Optional[Any] = None,
                 vision_max_pixels: int = 1_000_000):
        from tokenizers import Tokenizer

        self.rt = rt
        self.prefix_cache = prefix_cache if prefix_cache is not None else PrefixCache()
        self.model_name = model_name
        self.engine = engine
        self.width = int(width)
        self.default_thinking = bool(default_thinking)
        self.history_nudge = bool(history_nudge)
        self.meta_dir = meta_dir
        self.vision = vision  # lazily built VisionTower on first image request
        self.vision_max_pixels = int(vision_max_pixels)
        ids = set(int(x) for x in DEFAULT_STOP_IDS)
        ids.update(int(x) for x in (stop_ids or ()))
        eos = getattr(rt.config, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            ids.update(int(x) for x in eos)
        self.stop_ids = ids
        self.tok = Tokenizer.from_file(os.path.join(meta_dir, "tokenizer.json"))
        self.template = load_chat_template(meta_dir)
        self.lock = threading.Lock()
        self.created = int(create_time or time.time())

    # ---- prompt -------------------------------------------------------
    def render_chat(self, messages, *, enable_thinking: Optional[bool] = None,
                    tools: Optional[list] = None) -> str:
        if enable_thinking is None:
            enable_thinking = self.default_thinking
        return render_prompt(self.template, messages, enable_thinking=enable_thinking,
                             tools=tools)

    def render_chat_with_images(self, messages, *, enable_thinking: Optional[bool] = None,
                                tools: Optional[list] = None):
        if enable_thinking is None:
            enable_thinking = self.default_thinking
        return render_prompt_with_images(self.template, messages,
                                         enable_thinking=enable_thinking, tools=tools)

    # ---- vision (M13) --------------------------------------------------
    def get_vision(self):
        """Lazily build the vision tower (bf16, ~0.88GB) on first image request."""
        if self.vision is None:
            from . import vision as V

            meta = getattr(self.rt, "meta_dir", self.meta_dir)
            shard = getattr(self.rt, "shard_dir", None)
            device = str(getattr(self.rt, "device", "cuda"))
            self.vision = V.VisionTower(meta_dir=meta, shard_dir=shard,
                                        device=device, load_weights=True)
            sys.stderr.write(
                f"[serve] vision tower loaded in {self.vision.load_seconds:.1f}s "
                f"({self.vision.depth} layers, {self.vision.hidden}d -> "
                f"{self.vision.text_hidden}d)\n")
            sys.stderr.flush()
        return self.vision

    def vision_status(self) -> Dict[str, Any]:
        v = self.vision
        return {
            "loaded": v is not None,
            "max_pixels": self.vision_max_pixels,
            "info": ({"depth": v.depth, "hidden": v.hidden,
                      "text_hidden": v.text_hidden,
                      "load_seconds": round(getattr(v, "load_seconds", 0.0), 2)}
                     if v is not None else None),
        }

    def prepare_multimodal_inputs(self, prompt_text: str, image_sources: Sequence[str],
                                  max_pixels: Optional[int] = None):
        """Encode images and build (prompt_ids, inputs_embeds, position_ids, next_pos).

        Follows the official VL pipeline: expand each image placeholder to
        T*H*W/4 image tokens, run the vision tower + projector, scatter the
        projected embeddings into the text embedding at the image token
        positions, and compute 3-D M-RoPE position ids for the prompt.
        """
        import torch as _torch
        from . import vision as V

        vision = self.get_vision()
        cap = int(max_pixels or self.vision_max_pixels)
        pixel_list = []
        grids: List[List[int]] = []
        for src in image_sources:
            img = V.load_image_from_source(src)
            pv, grid = V.preprocess_image(img, max_pixels=cap)
            pixel_list.append(pv)
            grids.append([int(x) for x in grid])
        expanded = V.expand_image_placeholders(prompt_text, grids)
        prompt_ids = self.tokenize(expanded)
        n_img_tok = sum(1 for t in prompt_ids if t == V.IMAGE_TOKEN_ID)
        expected = sum(V.image_token_count(g) for g in grids)
        if n_img_tok != expected:
            raise ValueError(
                f"image token mismatch: prompt has {n_img_tok} image tokens, "
                f"vision grids expect {expected} (image placeholder was not expanded?)")
        rt = self.rt
        dev = getattr(rt, "device", _torch.device("cuda"))
        pixel = _torch.cat(pixel_list, dim=0)
        grid_t = _torch.tensor(grids, dtype=_torch.long)
        feats = vision(pixel, grid_t)  # [expected, text_hidden] bf16 on device
        ids = _torch.tensor([prompt_ids], dtype=_torch.long, device=dev)
        with _torch.inference_mode():
            emb = rt.model.word_embeddings(ids)  # [1, T, hidden]
            mask = (ids == V.IMAGE_TOKEN_ID).unsqueeze(-1).expand_as(emb)
            f = feats.to(device=emb.device, dtype=emb.dtype).reshape(-1)
            if int(mask.sum().item()) != int(f.numel()):
                raise ValueError(
                    f"embedding scatter mismatch: mask={int(mask.sum().item())} "
                    f"features={int(f.numel())}")
            emb = emb.masked_scatter(mask, f)
        pos, next_pos = V.compute_mrope_positions(prompt_ids, grids)
        pos_t = pos.unsqueeze(1).to(device=dev)  # [3, 1, T]
        return prompt_ids, emb, pos_t, next_pos, [tuple(g) for g in grids]

    def tokenize(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def decode_text(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)

    # ---- token streams ------------------------------------------------
    def _prefill_checkpointed(self, cache: TrackedCache, cache_ids: List[int],
                              suffix: List[int], pc: PrefixCache,
                              save_final: bool = True) -> torch.Tensor:
        """Prefill ``suffix`` into ``cache``, saving intermediate checkpoints.

        When ``pc.checkpoint_every > 0`` the suffix is forwarded in chunks and a
        snapshot is saved after every ``checkpoint_every`` committed tokens (M9:
        arbitrary-length prefix reuse).  Returns the last hidden state.
        """
        rt = self.rt
        every = pc.checkpoint_every if pc is not None else 0
        if every <= 0:
            h, cache = rt.forward_step(torch.tensor([suffix], dtype=torch.long), cache)
            cache_ids.extend(int(t) for t in suffix)
            if save_final and pc is not None and not pc.has(cache_ids):
                pc.save(cache_ids, cache)
            return h
        # chunked prefill with per-chunk checkpoints
        h = None
        i = 0
        while i < len(suffix):
            chunk = suffix[i:i + every]
            h, cache = rt.forward_step(torch.tensor([chunk], dtype=torch.long), cache)
            cache_ids.extend(int(t) for t in chunk)
            i += len(chunk)
            if pc is not None and not pc.has(cache_ids):
                pc.save(cache_ids, cache)
        return h

    def _ar_tokens(self, prompt_ids: List[int], max_tokens: int, temperature: float,
                   top_k: int, top_p: float, gen: torch.Generator,
                   abort: Optional[threading.Event],
                   cache: Optional[TrackedCache] = None, start: int = 0,
                   stats: Optional[Dict[str, Any]] = None,
                   pc: Optional[PrefixCache] = None) -> Iterator[int]:
        rt = self.rt
        stats = stats if stats is not None else {}
        if cache is None:
            cache = TrackedCache()
            start = 0
        cache_ids: List[int] = [int(t) for t in prompt_ids[:start]]
        suffix = prompt_ids[start:]
        try:
            h = self._prefill_checkpointed(cache, cache_ids, suffix, pc)
            logits = rt.logits(h).float()[0, -1].cpu()
            for i in range(max_tokens):
                if abort is not None and abort.is_set():
                    return
                nxt = pick_token(logits, temperature, top_k, top_p, gen)
                yield nxt
                if nxt in self.stop_ids or i + 1 >= max_tokens:
                    return
                if abort is not None and abort.is_set():
                    return
                h, cache = rt.forward_step(torch.tensor([[nxt]], dtype=torch.long), cache)
                cache_ids.append(int(nxt))
                logits = rt.logits(h).float()[0, -1].cpu()
        finally:
            stats["cache"] = cache
            stats["cache_ids"] = cache_ids

    def _ar_tokens_mm(self, prompt_ids: List[int], embeds: torch.Tensor,
                      position_ids: torch.Tensor, next_pos: int,
                      max_tokens: int, temperature: float, top_k: int, top_p: float,
                      gen: torch.Generator, abort: Optional[threading.Event],
                      stats: Optional[Dict[str, Any]] = None) -> Iterator[int]:
        """AR decode for a multimodal (image) prompt (M13).

        Prefills with pre-computed ``inputs_embeds`` and 3-D M-RoPE position
        ids, then decodes text tokens one at a time with increasing scalar
        positions (all three M-RoPE channels equal, matching the HF VL model's
        ``rope_deltas`` continuation).  Prefix cache is intentionally bypassed
        (the KV state depends on pixels, which the token ids do not capture).
        """
        rt = self.rt
        stats = stats if stats is not None else {}
        cache = TrackedCache()
        dev = getattr(rt, "device", None) or embeds.device
        try:
            h, cache = rt.forward_step(inputs_embeds=embeds, position_ids=position_ids,
                                       cache=cache)
            logits = rt.logits(h).float()[0, -1].cpu()
            pos = int(next_pos)
            for i in range(max_tokens):
                if abort is not None and abort.is_set():
                    return
                nxt = pick_token(logits, temperature, top_k, top_p, gen)
                yield nxt
                if nxt in self.stop_ids or i + 1 >= max_tokens:
                    return
                if abort is not None and abort.is_set():
                    return
                p = torch.full((3, 1, 1), pos, dtype=torch.long, device=dev)
                h, cache = rt.forward_step(
                    torch.tensor([[nxt]], dtype=torch.long), cache, position_ids=p)
                pos += 1
                logits = rt.logits(h).float()[0, -1].cpu()
        finally:
            stats["cache"] = None
            stats["cache_ids"] = None

    def _selfspec_tokens(self, prompt_ids: List[int], max_tokens: int, width: int,
                         temperature: float, top_k: int, top_p: float,
                         gen: torch.Generator,
                         abort: Optional[threading.Event],
                         stats: Dict[str, Any],
                         cache: Optional[TrackedCache] = None, start: int = 0,
                         pc: Optional[PrefixCache] = None) -> Iterator[int]:
        """Self-speculative token stream (M6 preview/verify rounds).

        Greedy when ``temperature <= 0`` or ``top_k == 1``; otherwise sampled
        speculative decoding with top_k/top_p filtering (M11).
        """
        rt = self.rt
        if cache is None:
            cache = TrackedCache()
            start = 0
        greedy = (temperature is None or float(temperature) <= 0.0) or int(top_k or 0) == 1
        cache_ids: List[int] = [int(t) for t in prompt_ids[:start]]
        if start < len(prompt_ids) - 1:
            suf = prompt_ids[start:-1]
            # checkpointed prefill (M9) for the committed prompt[:-1] prefix
            self._prefill_checkpointed(cache, cache_ids, suf, pc, save_final=False)
        if pc is not None and not pc.has(cache_ids):
            pc.save(cache_ids, cache)  # snapshot prompt[:-1] (pending is not committed)
        pending = int(prompt_ids[-1])
        emitted = rounds = passes = 0
        stats["tpf"] = None
        try:
            while emitted < max_tokens:
                if abort is not None and abort.is_set():
                    return
                ph = ss.preview_forward(rt, cache, pending, width=width, cap=None)
                d_ids, q = ss.draft_from_preview(rt, ph, greedy=greedy,
                                                 temperature=temperature, top_k=top_k,
                                                 top_p=top_p, generator=gen)
                inp = torch.cat(
                    [torch.tensor([[pending]], dtype=torch.long, device=d_ids.device),
                     d_ids.view(1, -1)], dim=1)
                vh, state = ss.verify_forward(rt, cache, inp, width=width)
                vlog = rt.logits(vh).float()[0]
                a, seq = ss.accept_verify(vlog, d_ids, q, greedy=greedy,
                                          temperature=temperature, top_k=top_k,
                                          top_p=top_p, generator=gen)
                committed = [pending] + [int(t) for t in seq[:a]]
                ss.commit_verify(cache, state, len(committed))
                cache_ids.extend(committed)
                rounds += 1
                passes += 2
                emitted += len(seq)
                pending = int(seq[-1])
                for t in seq:
                    yield int(t)
                    if int(t) in self.stop_ids:
                        return
        finally:
            stats["tpf"] = (emitted / passes) if passes else None
            stats["rounds"] = rounds
            stats["passes"] = passes
            stats["cache"] = cache
            stats["cache_ids"] = cache_ids

    # ---- chat stream --------------------------------------------------
    def stream_chat(self, messages: Sequence[Dict[str, Any]], *,
                    max_tokens: int = 512, temperature: float = 1.0,
                    top_k: int = 0, top_p: float = 1.0, seed: Optional[int] = None,
                    stop: Optional[Any] = None, enable_thinking: Optional[bool] = None,
                    tools: Optional[list] = None, engine: Optional[str] = None,
                    width: Optional[int] = None, nudge: Optional[Any] = None,
                    vision_max_pixels: Optional[int] = None,
                    abort: Optional[threading.Event] = None) -> Iterator[Dict[str, Any]]:
        if enable_thinking is None:
            enable_thinking = self.default_thinking
        messages = apply_history_nudge(messages, enabled=self.history_nudge,
                                       nudge=nudge, tools=tools)
        prompt_text, image_sources = self.render_chat_with_images(
            messages, enable_thinking=enable_thinking, tools=tools)
        if not image_sources:
            prompt_ids = self.tokenize(prompt_text)
            if not prompt_ids:
                raise ValueError("empty prompt after chat-template rendering")
        else:
            prompt_ids = []  # filled by prepare_multimodal_inputs below
        stops: List[str] = []
        if stop:
            stops = [stop] if isinstance(stop, str) else [str(s) for s in stop if s]
        eng = engine or self.engine
        if eng not in ("ar", "selfspec"):
            eng = "ar"
        is_mm = bool(image_sources)
        if is_mm:
            eng = "ar"  # self-spec path is text-only; image turns use plain AR
        greedy = (temperature is None or float(temperature) <= 0.0) or int(top_k or 0) == 1
        wh = int(width or self.width)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) if seed is not None else
                        (int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF))
        streamer = TextStreamer(self.tok, thinking=enable_thinking, stop_strings=stops)
        tc_parser = ToolCallParser() if tools else None
        pc = self.prefix_cache
        restored: Optional[TrackedCache] = None
        reused = 0
        stats: Dict[str, Any] = {"tpf": None, "reused": reused}
        if is_mm:
            # image turns: vision encode + embedding scatter + M-RoPE; the
            # prefix cache is bypassed because KV depends on pixel content.
            prompt_ids, mm_embeds, mm_pos, mm_next_pos, mm_grids = self.prepare_multimodal_inputs(
                prompt_text, image_sources, max_pixels=vision_max_pixels)
            stats["images"] = len(mm_grids)
            stats["image_tokens"] = sum(
                g[0] * g[1] * g[2] // 4 for g in mm_grids)
            stats["vision_seconds"] = round(float(getattr(self.vision, "load_seconds", 0.0)), 2)
            tok_iter = self._ar_tokens_mm(prompt_ids, mm_embeds, mm_pos, mm_next_pos,
                                          max_tokens, float(temperature), int(top_k or 0),
                                          float(top_p), gen, abort, stats=stats)
        else:
            if pc is not None and pc.enabled:
                entry = pc.find(prompt_ids)
                if entry is not None:
                    restored = pc.restore(entry)
                    reused = len(entry["tokens"])
                    stats["reused"] = reused
            if eng == "selfspec":
                tok_iter = self._selfspec_tokens(prompt_ids, max_tokens, wh,
                                                 float(temperature), int(top_k or 0),
                                                 float(top_p), gen, abort, stats,
                                                 cache=restored, start=reused, pc=pc)
            else:
                tok_iter = self._ar_tokens(prompt_ids, max_tokens, float(temperature),
                                           int(top_k or 0), float(top_p), gen, abort,
                                           cache=restored, start=reused, stats=stats, pc=pc)
        produced = 0
        finish_reason: Optional[str] = None
        failed = False
        tool_calls: Optional[List[Dict[str, Any]]] = None
        try:
            for tid in tok_iter:
                if abort is not None and abort.is_set():
                    finish_reason = "abort"
                    break
                if tid in self.stop_ids:
                    finish_reason = "stop"
                    break
                produced += 1
                for d in streamer.push(tid):
                    if tc_parser is not None and d["content"]:
                        # route any complete/in-progress tool-call XML out of
                        # the visible content and into tool_calls deltas
                        for delta in tc_parser.feed(d["content"]):
                            if "content" in delta:
                                yield {"type": "delta", "reasoning": "",
                                       "content": delta["content"]}
                            else:
                                yield {"type": "tool_call", **delta}
                    else:
                        yield {"type": "delta", "reasoning": d["reasoning"],
                               "content": d["content"]}
                if streamer.done_reason == "stop":
                    finish_reason = "stop"
                    break
                if produced >= max_tokens:
                    finish_reason = "length"
                    break
        except BaseException:
            failed = True
            raise
        finally:
            close = getattr(tok_iter, "close", None)
            if close is not None:
                close()
            if (not failed and pc is not None and pc.enabled
                    and stats.get("cache") is not None
                    and stats.get("cache_ids") is not None):
                try:
                    cache_ids = stats["cache_ids"]
                    if len(cache_ids) == int(stats["cache"].seen) and not pc.has(cache_ids):
                        pc.save(cache_ids, stats["cache"])
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f"[prefix_cache] save failed: {exc}\n")
        if tc_parser is not None:
            tool_calls = tc_parser.result()
            if tool_calls and finish_reason in (None, "stop"):
                # the model emitted a tool call -> the turn ends on it
                finish_reason = "tool_calls"
        if finish_reason is None:
            finish_reason = "length" if produced >= max_tokens else "stop"
        yield {
            "type": "finish",
            "reason": finish_reason,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": produced,
            "tpf": stats.get("tpf"),
            "engine": eng,
            "cached_tokens": reused,
            "tool_calls": tool_calls,
            "images": stats.get("images"),
            "image_tokens": stats.get("image_tokens"),
        }


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------
def _parse_generation_params(body: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    def _num(key, cast, default):
        v = body.get(key)
        if v is None:
            return default
        return cast(v)

    mt = body.get("max_completion_tokens")
    if mt is None:
        mt = body.get("max_tokens")
    max_tokens = int(mt) if mt is not None else int(defaults["max_tokens"])
    if max_tokens <= 0:
        raise ValueError("`max_tokens` must be positive")
    max_tokens = min(max_tokens, 8192)
    temperature = _num("temperature", float, float(defaults["temperature"]))
    if temperature < 0:
        raise ValueError("`temperature` must be >= 0")
    top_p = _num("top_p", float, float(defaults["top_p"]))
    top_k = _num("top_k", int, int(defaults["top_k"]))
    seed = body.get("seed")
    seed = int(seed) if seed is not None else None
    stop = body.get("stop")
    if stop is not None and not isinstance(stop, (str, list)):
        raise ValueError("`stop` must be a string or a list of strings")
    n = body.get("n", 1)
    if n not in (1, None):
        raise ValueError("only n=1 is supported")
    ctkw = body.get("chat_template_kwargs") or {}
    thinking = body.get("enable_thinking", ctkw.get("enable_thinking"))
    llada3 = body.get("llada3") or {}
    if not isinstance(llada3, dict):
        raise ValueError("`llada3` must be an object")
    nudge = llada3.get("nudge")
    if nudge is not None and not isinstance(nudge, (bool, str)):
        raise ValueError("`llada3.nudge` must be a boolean or a string")
    vmp = llada3.get("vision_max_pixels")
    if vmp is not None:
        if not isinstance(vmp, (int, float)) or isinstance(vmp, bool) or int(vmp) <= 0:
            raise ValueError("`llada3.vision_max_pixels` must be a positive integer")
        vmp = int(vmp)
    return {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "stop": stop,
        "enable_thinking": thinking,
        "tools": body.get("tools"),
        "engine": llada3.get("engine"),
        "width": llada3.get("width"),
        "nudge": nudge,
        "vision_max_pixels": vmp,
    }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "llada3-rocm/0.7"

    # -- plumbing -------------------------------------------------------
    def setup(self):  # noqa: D401
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, fmt, *args):  # noqa: D401
        if getattr(self.server, "quiet", False):
            return
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, obj: Any, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str, typ: str = "invalid_request_error",
               param: Optional[str] = None, code: Optional[str] = None):
        self._send_json({"error": {"message": message, "type": typ,
                                   "param": param, "code": code}}, status=status)

    def _chunk(self, data: bytes):
        self.wfile.write(("%X\r\n" % len(data)).encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")

    def _sse(self, obj: Any):
        self._chunk(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))

    def _sse_comment(self, text: str):
        self._chunk((": " + text + "\n\n").encode("utf-8"))

    # -- GET ------------------------------------------------------------
    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors()
        self.end_headers()

    def do_GET(self):  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/") or "/"
        engine = self.server.engine
        if path == "/health":
            return self._send_json({"status": "ok", "model": engine.model_name})
        if path == "/v1/models":
            return self._send_json({"object": "list", "data": [{
                "id": engine.model_name, "object": "model",
                "created": engine.created, "owned_by": "llada3-rocm"}]})
        if path.startswith("/v1/models/") and path[len("/v1/models/"):]:
            mid = path[len("/v1/models/"):]
            if mid != engine.model_name:
                return self._error(404, f"model {mid!r} not found", "not_found_error")
            return self._send_json({"id": engine.model_name, "object": "model",
                                    "created": engine.created, "owned_by": "llada3-rocm"})
        if path == "/v1/status":
            rt = engine.rt
            snap = rt.stats.snapshot() if hasattr(rt, "stats") else {}
            pc = getattr(engine, "prefix_cache", None)
            return self._send_json({
                "model": engine.model_name, "engine": engine.engine,
                "width": engine.width, "thinking_default": engine.default_thinking,
                "prefix_cache": pc.info() if pc is not None else None,
                "vision": (engine.vision_status() if hasattr(engine, "vision_status") else None),
                "stats": snap})
        return self._error(404, f"no route for GET {path}", "not_found_error")

    # -- POST -----------------------------------------------------------
    def do_POST(self):  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path not in ("/v1/chat/completions", "/v1/chat/completions/stream"):
            return self._error(404, f"no route for POST {path}", "not_found_error")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self._error(400, "empty request body")
        if length > 128 * 1024 * 1024:
            return self._error(413, "request body too large")
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
        except Exception as exc:  # noqa: BLE001
            return self._error(400, f"invalid JSON body: {exc}")
        try:
            return self._handle_chat(body)
        except ValueError as exc:
            return self._error(400, str(exc))
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return None

    def _handle_chat(self, body: Dict[str, Any]):
        engine = self.server.engine
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return self._error(400, "`messages` must be a non-empty list", param="messages")
        params = _parse_generation_params(body, self.server.gen_defaults)
        model = body.get("model") or engine.model_name
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        stream = bool(body.get("stream", False))
        if stream:
            return self._stream_response(body, messages, params, cid, created, model)
        return self._blocking_response(messages, params, cid, created, model)

    # -- non-streaming --------------------------------------------------
    def _blocking_response(self, messages, params, cid, created, model):
        engine = self.server.engine
        content: List[str] = []
        reasoning: List[str] = []
        finish: Optional[Dict[str, Any]] = None
        with engine.lock:
            for ev in engine.stream_chat(messages, **params):
                if ev["type"] == "delta":
                    if ev.get("reasoning"):
                        reasoning.append(ev["reasoning"])
                    if ev.get("content"):
                        content.append(ev["content"])
                elif ev["type"] == "finish":
                    finish = ev
        finish = finish or {"reason": "stop", "prompt_tokens": 0, "completion_tokens": 0,
                            "tpf": None, "engine": engine.engine, "cached_tokens": 0,
                            "tool_calls": None}
        msg: Dict[str, Any] = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if finish.get("tool_calls"):
            msg["tool_calls"] = finish["tool_calls"]
            if not msg["content"]:
                msg["content"] = None
        usage = {
            "prompt_tokens": int(finish["prompt_tokens"]),
            "completion_tokens": int(finish["completion_tokens"]),
            "total_tokens": int(finish["prompt_tokens"]) + int(finish["completion_tokens"]),
            "prompt_tokens_details": {"cached_tokens": int(finish.get("cached_tokens") or 0)},
        }
        if finish.get("tpf") is not None:
            usage["tpf"] = round(float(finish["tpf"]), 3)
        return self._send_json({
            "id": cid, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish["reason"]}],
            "usage": usage,
        })

    # -- streaming (SSE over chunked transfer) ---------------------------
    def _stream_response(self, body, messages, params, cid, created, model):
        engine = self.server.engine
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        abort = threading.Event()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self._cors()
        self.end_headers()

        def chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None,
                  usage: Optional[Dict[str, Any]] = None, choices_out: bool = True):
            obj: Dict[str, Any] = {
                "id": cid, "object": "chat.completion.chunk", "created": created,
                "model": model,
                "choices": [] if not choices_out else [{
                    "index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            if usage is not None:
                obj["usage"] = usage
            self._sse(obj)

        try:
            self._sse_comment("processing")
            finish: Optional[Dict[str, Any]] = None
            usage: Optional[Dict[str, Any]] = None
            try:
                engine.lock.acquire()
                try:
                    chunk({"role": "assistant", "content": ""})
                    for ev in engine.stream_chat(messages, abort=abort, **params):
                        if abort.is_set():
                            break
                        if ev["type"] == "delta":
                            delta: Dict[str, Any] = {}
                            if ev.get("reasoning"):
                                delta["reasoning_content"] = ev["reasoning"]
                            if ev.get("content"):
                                delta["content"] = ev["content"]
                            if delta:
                                chunk(delta)
                        elif ev["type"] == "tool_call":
                            tc: Dict[str, Any] = {}
                            if ev.get("tool_call_index") is not None:
                                tc["index"] = int(ev["tool_call_index"])
                            if ev.get("tool_call_id"):
                                tc["id"] = ev["tool_call_id"]
                            if ev.get("tool_call_type"):
                                tc["type"] = ev["tool_call_type"]
                            if ev.get("tool_call_name"):
                                tc["function"] = {"name": ev["tool_call_name"],
                                                  "arguments": ""}
                            if ev.get("tool_call_arguments"):
                                tc.setdefault("function", {})["arguments"] = ev["tool_call_arguments"]
                            if tc:
                                chunk({"tool_calls": [tc]})
                        elif ev["type"] == "finish":
                            finish = ev
                finally:
                    engine.lock.release()
            finally:
                if finish is None:
                    finish = {"reason": "stop", "prompt_tokens": 0, "completion_tokens": 0,
                              "tpf": None, "cached_tokens": 0}
                usage = {
                    "prompt_tokens": int(finish["prompt_tokens"]),
                    "completion_tokens": int(finish["completion_tokens"]),
                    "total_tokens": int(finish["prompt_tokens"]) + int(finish["completion_tokens"]),
                    "prompt_tokens_details": {
                        "cached_tokens": int(finish.get("cached_tokens") or 0)},
                }
                if finish.get("tpf") is not None:
                    usage["tpf"] = round(float(finish["tpf"]), 3)
                chunk({}, finish_reason=finish["reason"], usage=usage)
                if include_usage:
                    chunk({}, finish_reason=None, usage=usage, choices_out=False)
                self._sse_comment("done")
                self._chunk(b"data: [DONE]\n\n")
                try:
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            abort.set()
            return None


# --------------------------------------------------------------------------
# server factory / CLI
# --------------------------------------------------------------------------
def make_server(engine, host: str = "127.0.0.1", port: int = 8080, *,
                gen_defaults: Optional[Dict[str, Any]] = None,
                quiet: bool = False) -> ThreadingHTTPServer:
    defaults = {"max_tokens": 512, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    if gen_defaults:
        defaults.update(gen_defaults)

    class _Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = _Server((host, port), _Handler)
    srv.engine = engine
    srv.gen_defaults = defaults
    srv.quiet = quiet
    return srv


def build_runtime(layers: int = 42, per_layer: int = 208, q4_dir: Optional[str] = DEFAULT_Q4_DIR,
                  shard_dir: str = DEFAULT_SHARD_DIR, meta_dir: str = DEFAULT_META_DIR,
                  prebuild_graphs: bool = True) -> StreamingLLaDA3:
    t0 = time.time()
    rt = StreamingLLaDA3(shard_dir=shard_dir, meta_dir=meta_dir, layer_limit=layers,
                         q4_dir=q4_dir, per_layer_cache=per_layer, expert_cache=64,
                         resident_layers=True, packed_arena=q4_dir is not None)
    rt.prefill_chunk = 32
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    ncap = 0
    if prebuild_graphs and rt.arena is not None:
        tw = time.time()
        ncap = rt.prebuild_expert_graphs()
        sys.stderr.write(f"[serve] prebuilt {ncap} expert graphs in {time.time()-tw:.1f}s\n")
    sys.stderr.write(
        f"[serve] init {time.time()-t0:.1f}s layers={rt.num_layers} per_layer={per_layer} "
        f"gpu_alloc={alloc:.2f}GB\n")
    sys.stderr.flush()
    return rt


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for LLaDA3 (ROCm)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--layers", type=int, default=42)
    ap.add_argument("--per-layer", type=int, default=208)
    ap.add_argument("--q4", default=DEFAULT_Q4_DIR)
    ap.add_argument("--shard", default=DEFAULT_SHARD_DIR)
    ap.add_argument("--meta", default=DEFAULT_META_DIR)
    ap.add_argument("--engine", choices=["ar", "selfspec"], default="ar",
                    help="default decode engine (selfspec = greedy self-speculative, M6)")
    ap.add_argument("--width", type=int, default=8, help="self-spec draft width")
    ap.add_argument("--thinking", choices=["on", "off"], default="off",
                    help="default enable_thinking for chat template")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512,
                    help="default max_tokens when the request omits it")
    ap.add_argument("--no-prebuild", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="disable M8 prefix state cache (full prefill every request)")
    ap.add_argument("--prefix-entries", type=int, default=4,
                    help="max cached prefix snapshots (LRU)")
    ap.add_argument("--prefix-min", type=int, default=32,
                    help="min token prefix length to cache/reuse")
    ap.add_argument("--prefix-max-mb", type=int, default=1200,
                    help="memory budget for cached snapshots (MB)")
    ap.add_argument("--prefix-storage", choices=["gpu", "cpu", "pinned", "disk"],
                    default="gpu",
                    help="where prefix snapshots live: gpu (VRAM), cpu/pinned "
                         "(host RAM), disk (CPU snapshot + torch.save)")
    ap.add_argument("--prefix-disk-dir", default=None,
                    help="directory for --prefix-storage disk snapshots")
    ap.add_argument("--prefix-checkpoint-every", type=int, default=0,
                    help="M9: save an intermediate prefix checkpoint every N "
                         "tokens during prefill (0 = only the final prompt, M8)")
    ap.add_argument("--history-nudge", action="store_true",
                    help="append a length/style reminder to the last user turn "
                         "in multi-turn requests (anti anchoring, M14); can be "
                         "disabled or overridden per request via llada3.nudge")
    ap.add_argument("--vision-max-pixels", type=int, default=1_000_000,
                    help="M13: max pixels per input image after smart_resize "
                         "(default 1,000,000 ~ 1000 tokens; official cap 4,194,304 "
                         "would be ~4096 tokens and much slower to prefill)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    rt = build_runtime(args.layers, args.per_layer, args.q4, args.shard, args.meta,
                       prebuild_graphs=not args.no_prebuild)
    pc = PrefixCache(max_entries=args.prefix_entries, min_prefix=args.prefix_min,
                     max_bytes=int(args.prefix_max_mb) * 1_000_000,
                     enabled=not args.no_prefix_cache,
                     storage=args.prefix_storage, disk_dir=args.prefix_disk_dir,
                     checkpoint_every=args.prefix_checkpoint_every)
    engine = ChatEngine(rt, meta_dir=args.meta, model_name=args.model, engine=args.engine,
                        width=args.width, default_thinking=(args.thinking == "on"),
                        prefix_cache=pc, history_nudge=args.history_nudge,
                        vision_max_pixels=args.vision_max_pixels)
    srv = make_server(engine, args.host, args.port, quiet=args.quiet, gen_defaults={
        "max_tokens": args.max_tokens, "temperature": args.temperature,
        "top_p": args.top_p, "top_k": args.top_k})
    url = f"http://{args.host}:{args.port}"
    sys.stderr.write(
        f"[serve] ready: {url}/v1  model={args.model} engine={args.engine} "
        f"thinking={args.thinking} prefix_cache={pc.enabled}\n")
    sys.stderr.flush()
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
