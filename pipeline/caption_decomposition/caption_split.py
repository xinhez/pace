"""Split a compound-figure caption into one subcaption per panel (MedPMC InternVL).

Wraps `medpmc-caption-separation-internvl-2.5-4b-mpo`, a supervised fine-tune of
InternVL2.5-4B-MPO on 1,361 manually annotated MedICaT samples plus 20,601
GPT-4-generated synthetic examples. Its paper reports F1 81.4 / ROUGE-L 85.3 on
MedICaT caption separation, against 48.5 / 44.4 for the rule-based PMC-OA pipeline
and 75.2 / 76.9 for zero-shot GPT-4 Turbo — which is why this is a model and not a
pile of regexes.

Inputs, per the model card: the compound figure first, then the ordered panel
crops, then the parent caption. Output is subcaptions joined by `||`, one per
panel, in the same order.

Public API:
    load_model(path, device)                              -> (model, tokenizer)
    split_caption(model, tok, figure, panels, caption)    -> SplitResult
"""
from __future__ import annotations

import os

# Everything model-related lives under models/. transformers otherwise defaults to
# ~/.cache/huggingface, which on this cluster is root-owned and unwritable — that is
# what made this checkpoint unloadable until the remote code was vendored. Even a
# fully local trust_remote_code load writes an unpacked copy into HF_HOME/modules, so
# this has to be set before transformers is imported, not at call time.
_MODELS = os.environ.get("PACE_MODELS", "models")
os.environ.setdefault("HF_HOME", f"{_MODELS}/hf_cache")

from dataclasses import dataclass, asdict, field

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

_DEFAULT_MODEL = os.path.join(_MODELS, "MedPMC-CaptionSeparation")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TILE = 448
# The compound figure gets the config's full tile budget; panel crops get one tile
# each. A 9-panel figure at 6 tiles per image would be ~18k image tokens against a
# 32k context, and panel crops are small and uniform enough that tiling them buys
# little. Both are arguments, so this is a default and not a constraint.
FIG_TILES = 6
PANEL_TILES = 1

PROMPT = (
    "Your task is to separate the given caption into subcaptions. You are provided "
    "with a compound figure, {n} subfigures, and a main caption. For each subfigure, "
    "extract the corresponding subcaption from the main caption and separate them "
    'using "||". Make sure the number and order of subcaptions match the given '
    "subfigures.\n\n"
    "# Compound Figure\n<image>\n{blocks}\n# Main Caption\n{caption}"
)


@dataclass
class SplitResult:
    subcaptions: list[str]
    n_panels: int
    raw: str = ""
    error: str | None = None
    truncated: bool = False   # model returned fewer/more subcaptions than panels
    capped: bool = False      # generation stopped at max_new_tokens, so the text is
                              # cut off mid-word. Distinct from `truncated`: the
                              # subcaption count can be correct and the last one
                              # still be severed. ~2% of figures, measured.

    def to_dict(self) -> dict:
        return asdict(self)


# ── InternVL image preprocessing (dynamic tiling, per the base model card) ────

def _transform():
    return T.Compose([
        T.Lambda(lambda im: im.convert("RGB") if im.mode != "RGB" else im),
        T.Resize((TILE, TILE), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _best_ratio(ar, ratios, w, h):
    best, best_diff, area = (1, 1), float("inf"), w * h
    for r in ratios:
        target = r[0] / r[1]
        diff = abs(ar - target)
        if diff < best_diff or (diff == best_diff and area > 0.5 * TILE * TILE * r[0] * r[1]):
            if diff < best_diff:
                best, best_diff = r, diff
            elif area > 0.5 * TILE * TILE * r[0] * r[1]:
                best = r
    return best


def _tiles(image, max_num, use_thumbnail=True):
    """Split an image into up to `max_num` 448px tiles, closest aspect ratio first."""
    w, h = image.size
    if max_num <= 1:
        return [image.resize((TILE, TILE), Image.BICUBIC)]
    ratios = sorted({(i, j) for n in range(1, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if i * j <= max_num and i * j >= 1}, key=lambda x: x[0] * x[1])
    r = _best_ratio(w / h, ratios, w, h)
    tw, th = TILE * r[0], TILE * r[1]
    resized = image.resize((tw, th), Image.BICUBIC)
    out = []
    for i in range(r[0] * r[1]):
        box = ((i % (tw // TILE)) * TILE, (i // (tw // TILE)) * TILE,
               ((i % (tw // TILE)) + 1) * TILE, ((i // (tw // TILE)) + 1) * TILE)
        out.append(resized.crop(box))
    if use_thumbnail and len(out) != 1:
        out.append(image.resize((TILE, TILE), Image.BICUBIC))
    return out


def _pixels(image, max_num):
    tf = _transform()
    tiles = _tiles(image, max_num)
    return torch.stack([tf(t) for t in tiles])


# ── Model ─────────────────────────────────────────────────────────────────────

def load_model(path: str = _DEFAULT_MODEL, device: str = "cuda"):
    """Load the caption separation model. Needs transformers 4.x — the checkpoint
    ships OpenGVLab remote code that defines `_tied_weights_keys`, which
    transformers 5.x renamed, so 5.x raises AttributeError on load."""
    import sys
    # the checkpoint ships conversation.py alongside the weights; the batched path
    # needs get_conv_template from it to build prompts exactly as chat() does
    if path not in sys.path:
        sys.path.insert(0, path)
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval().to(device)
    # InternVLChatModel.__init__ pins the inner LM to `eager` whenever flash_attn is
    # absent, and the wrapper rejects attn_implementation= itself. Qwen2 does support
    # sdpa, which measured ~1.6x faster with identical output, so set it directly.
    model.language_model.config._attn_implementation = "sdpa"
    return model, tok


def split_caption(model, tok, figure, panels, caption,
                  max_new_tokens=1024, fig_tiles=FIG_TILES,
                  panel_tiles=PANEL_TILES) -> SplitResult:
    """Return one subcaption per panel image, in panel order.

    `figure` is the whole compound figure, `panels` the ordered crops.
    """
    n = len(panels)
    if n == 0:
        return SplitResult([], 0, error="no_panels")
    if not caption or not caption.strip():
        return SplitResult([], n, error="no_caption")

    try:
        px = [_pixels(figure, fig_tiles)] + [_pixels(p, panel_tiles) for p in panels]
        num_patches = [p.shape[0] for p in px]
        pixel_values = torch.cat(px).to(torch.bfloat16).to(model.device)
        blocks = "\n".join("# Subfigure\n<image>" for _ in range(n))
        question = PROMPT.format(n=n, blocks=blocks, caption=caption.strip())

        with torch.inference_mode():
            out = model.chat(
                tok, pixel_values, question,
                dict(max_new_tokens=max_new_tokens, do_sample=False),
                num_patches_list=num_patches,
            )
    except Exception as e:
        return SplitResult([], n, error=f"{type(e).__name__}:{str(e)[:120]}")

    subs = [s.strip() for s in out.split("||")]
    return SplitResult(subcaptions=subs, n_panels=n, raw=out,
                       truncated=len(subs) != n)


def split_captions_batch(model, tok, items, max_new_tokens=1024):
    """Same as split_caption, for several figures at once, in input order.

    `items` are (figure, panels, caption) triples. Batching is ~2.5x faster than
    one figure at a time, but only if the caller sorts by prompt length first —
    a batch is padded to its longest member, so a 2-panel figure batched with an
    11-panel one wastes most of the compute. See README for the measurements.

    `model.batch_chat` cannot be used: it expands only the FIRST <image> token per
    sample, so it supports one image per prompt, while ours is the compound figure
    plus one crop per panel. The query construction below mirrors `chat`'s loop —
    one expansion per image, in order — and then left-pads the batch.
    """
    from conversation import get_conv_template
    ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.img_context_token_id = ctx_id

    queries, pixel, meta, eos = [], [], [], None
    for figure, panels, caption in items:
        n = len(panels)
        px = [_pixels(figure, FIG_TILES)] + [_pixels(p, PANEL_TILES) for p in panels]
        blocks = "\n".join("# Subfigure\n<image>" for _ in range(n))
        t = get_conv_template(model.template)
        t.system_message = model.system_message
        t.append_message(t.roles[0],
                         PROMPT.format(n=n, blocks=blocks, caption=caption.strip()))
        t.append_message(t.roles[1], None)
        q = t.get_prompt()
        for p in px:
            q = q.replace("<image>",
                          "<img>" + "<IMG_CONTEXT>" * model.num_image_token * p.shape[0]
                          + "</img>", 1)
        queries.append(q)
        pixel += px
        meta.append(n)
        eos = tok.convert_tokens_to_ids(t.sep.strip())

    tok.padding_side = "left"
    enc = tok(queries, return_tensors="pt", padding=True)
    pv = torch.cat(pixel).to(torch.bfloat16).to(model.device)
    with torch.inference_mode():
        gen = model.generate(pixel_values=pv,
                             input_ids=enc["input_ids"].to(model.device),
                             attention_mask=enc["attention_mask"].to(model.device),
                             max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=eos)

    sep = get_conv_template(model.template).sep.strip()
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    out = []
    for row, txt, n in zip(gen, texts, meta):
        # A sequence that finished emitted eos; the padding after it is eos too, so
        # "last token" is ambiguous. A sequence that hit the cap never emitted one
        # at all, so absence of eos anywhere is the unambiguous signal. Counting
        # non-pad tokens does NOT work -- it reported 25% against a true 2%,
        # because bucketed batches pad short rows.
        capped = bool((row == eos).sum() == 0)
        t = txt.split(sep)[0].strip()
        subs = [s.strip() for s in t.split("||")]
        out.append(SplitResult(subcaptions=subs, n_panels=n, raw=t,
                               truncated=len(subs) != n, capped=capped))
    return out
