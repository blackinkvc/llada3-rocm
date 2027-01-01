"""M13: vision tower helpers (pure python / tiny tensors, no weights needed)."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from llada3_rocm import server as S  # noqa: E402
from llada3_rocm import vision as V  # noqa: E402

META_DIR = os.environ.get("LLADA3_META_DIR", r"E:/LLaDA3-ROCm/weights/meta")


def _img(w=64, h=64):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = 200
    arr[: h // 2, :, 1] = 120
    return Image.fromarray(arr, mode="RGB")


def test_smart_resize_and_preprocess_shapes():
    assert V.smart_resize(64, 64, factor=32) == (64, 64)
    # 1000x500 -> area ~500k within [4096, 4M]; rounded to multiples of 32
    h, w = V.smart_resize(500, 1000, factor=32)
    assert h % 32 == 0 and w % 32 == 0
    # oversize image gets shrunk under max_pixels, keeping aspect ratio roughly
    h, w = V.smart_resize(4000, 3000, factor=32, max_pixels=1_000_000)
    assert h * w <= 1_000_000 and h % 32 == 0 and w % 32 == 0
    # tiny image gets upscaled above min_pixels
    h, w = V.smart_resize(8, 8, factor=32, min_pixels=4096)
    assert h * w >= 4096 and h % 32 == 0 and w % 32 == 0

    pv, grid = V.preprocess_image(_img(64, 64))
    assert tuple(pv.shape) == (16, 3 * 2 * 16 * 16) == (16, 1536)
    assert pv.dtype == torch.float32
    assert grid == (1, 4, 4)
    assert V.image_token_count(grid) == 4
    pv2, grid2 = V.preprocess_image(_img(96, 64))
    assert tuple(pv2.shape) == (24, 1536) and grid2 == (1, 4, 6)


def test_expand_image_placeholders():
    prompt = "a<|vision_start|><|image_pad|><|vision_end|>b"
    out = V.expand_image_placeholders(prompt, [(1, 4, 6)])  # 4*6/4 = 6 tokens
    assert out == "a<|vision_start|>" + "<|image_pad|>" * 6 + "<|vision_end|>\nb"
    # two images expand in order
    p2 = "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>"
    o2 = V.expand_image_placeholders(p2, [(1, 4, 4), (1, 4, 6)])
    assert o2.count("<|image_pad|>") == 4 + 6
    assert o2.count("<|vision_end|>\n") == 2


def test_compute_mrope_positions_text_and_image():
    S_, I_, E_ = V.VISION_START_TOKEN_ID, V.IMAGE_TOKEN_ID, V.VISION_END_TOKEN_ID
    tokens = [11, 22, S_, I_, I_, I_, I_, E_, 33, 44]
    pos, nxt = V.compute_mrope_positions(tokens, [(1, 4, 4)])
    assert pos.shape == (3, len(tokens))
    # leading text incl. vision_start: positions 0,1,2 on all channels
    assert pos[:, :3].tolist() == [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
    # image t/h/w (matches official get_rope_index): st_idx=0 for the first
    # segment, t_index = 0 + text_len(3) + 0 = 3; h = [0,0,1,1]+3; w=[0,1,0,1]+3
    assert pos[0, 3:7].tolist() == [3, 3, 3, 3]
    assert pos[1, 3:7].tolist() == [3, 3, 4, 4]
    assert pos[2, 3:7].tolist() == [3, 4, 3, 4]
    # trailing text (vision_end + two text tokens) start at T_max+1 = 4
    assert pos[:, 7:].tolist() == [[4, 5, 6], [4, 5, 6], [4, 5, 6]]
    assert nxt == 7
    # mismatch between placeholders and grids raises
    with pytest.raises(ValueError):
        V.compute_mrope_positions(tokens, [(1, 4, 4), (1, 4, 4)])


def test_split_content_and_history_nudge_with_images():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": [
            {"type": "text", "text": "描述这张图"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]},
    ]
    norm, imgs = S.normalize_messages_with_images(msgs)
    assert imgs == ["data:image/png;base64,AAAA"]
    assert isinstance(norm[-1]["content"], list)
    assert norm[-1]["content"][1] == {"type": "image"}
    # nudge must leave image turns untouched (and not raise)
    out = S.apply_history_nudge(msgs, enabled=True)
    assert out is msgs
    # text-only content still collapses to a plain string
    norm2, imgs2 = S.normalize_messages_with_images(
        [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
    assert norm2[0]["content"] == "ab" and imgs2 == []
    with pytest.raises(ValueError):
        S.normalize_messages_with_images(
            [{"role": "user", "content": [{"type": "video", "video": "x"}]}])
    with pytest.raises(ValueError):
        S.normalize_messages_with_images(
            [{"role": "user", "content": [{"type": "image_url"}]}])


def test_vision_http_param():
    defaults = {"max_tokens": 16, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    p = S._parse_generation_params({"messages": [], "llada3": {"vision_max_pixels": 500000}}, defaults)
    assert p["vision_max_pixels"] == 500000
    p = S._parse_generation_params({"messages": []}, defaults)
    assert p["vision_max_pixels"] is None
    with pytest.raises(ValueError):
        S._parse_generation_params({"messages": [], "llada3": {"vision_max_pixels": -1}}, defaults)


def test_render_prompt_with_images_template():
    if not os.path.exists(os.path.join(META_DIR, "chat_template.jinja")):
        pytest.skip("chat template not available")
    tpl = S.load_chat_template(META_DIR)
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "看图"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]
    text, imgs = S.render_prompt_with_images(tpl, msgs, enable_thinking=False)
    assert imgs == ["data:image/png;base64,AAAA"]
    assert "<|vision_start|><|image_pad|><|vision_end|>" in text
    assert "看图" in text
