"""Charset / vocabulary layer.

Turns the JSON config into a flat *index space* of glyphs plus the metadata the
renderer needs:

    symbols      : str   -- global index space, one entry per renderable glyph
    font_key[i]  : str   -- which font ("mono" / "cjk") glyph i must be rasterised with
    ramp_idx     : int[] -- ASCII density ramp indices, ordered dark -> bright
    edge_idx     : int[] -- direction glyphs, ordered | - / \\
    cat_words    : {cat: int[]}
    cat_color    : {cat: (r, g, b)}

Everything downstream (atlas, renderer) only ever speaks in *global glyph
indices*, so adding a language or a ramp is a config-only change.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

MONO = "mono"
CJK = "cjk"
EXTB = "extb"      # CJK Ext-B and beyond: not in Source Han Sans, needs a fallback


def font_key_for(ch: str) -> str:
    """Route a glyph to the font that can actually draw it.

    Extension-B ideographs (like 𠈌 U+2020C) are outside the BMP and are simply
    absent from Source Han Sans / Noto Sans SC, so they get their own key and a
    fallback face (SimSun-ExtB) rather than rendering as a blank box.
    """
    return EXTB if ord(ch) > 0xFFFF else (CJK if _is_wide(ch) else MONO)


def _is_wide(ch: str) -> bool:
    """True for full-width (CJK) glyphs -> rendered with the CJK font."""
    o = ord(ch)
    return (
        0x2E80 <= o <= 0x9FFF
        or 0xF900 <= o <= 0xFAFF
        or 0xFF00 <= o <= 0xFF60
        or 0x3000 <= o <= 0x303F
    )


@dataclass
class CharSet:
    symbols: str
    font_key: List[str]
    ramp_idx: np.ndarray
    edge_idx: np.ndarray
    cat_words: Dict[str, np.ndarray]
    cat_color: Dict[str, tuple]
    class_to_cat: Dict[str, str]
    style: dict
    ramp_name: str = "ascii"
    unified_idx: np.ndarray | None = None
    ramps: Dict[str, np.ndarray] = field(default_factory=dict)
    _lookup: Dict[str, int] = field(default_factory=dict, repr=False)

    # -- construction ----------------------------------------------------
    @classmethod
    def build(cls, cfg: dict, style_name: str = "semantic") -> "CharSet":
        if style_name not in cfg["styles"]:
            raise KeyError(f"unknown style {style_name!r}; have {list(cfg['styles'])}")
        style = cfg["styles"][style_name]

        symbols: List[str] = []
        lookup: Dict[str, int] = {}

        def intern(ch: str) -> int:
            if ch not in lookup:
                lookup[ch] = len(symbols)
                symbols.append(ch)
            return lookup[ch]

        # 1) background density ramp
        ramp_name = style.get("background_ramp", "ascii")
        ramp = cfg["ramps"][ramp_name]
        ramp_idx = np.array([intern(c) for c in ramp], dtype=np.int32)

        # every declared ramp is interned, so the typesetter can switch ramp for
        # large blocks (a giant '+' reads as a shape; a giant 'H' reads as type)
        all_ramps: Dict[str, np.ndarray] = {}
        for _rn, _rc in cfg["ramps"].items():
            all_ramps[_rn] = np.array([intern(c) for c in _rc], dtype=np.int32)

        # 2) edge direction glyphs
        edge_idx = np.array([intern(c) for c in cfg["edge_chars"]], dtype=np.int32)

        # 3) per-category word banks
        cat_words: Dict[str, np.ndarray] = {}
        cat_color: Dict[str, tuple] = {}
        for cat, spec in cfg["categories"].items():
            cat_words[cat] = np.array([intern(c) for c in spec["words"]], dtype=np.int32)
            cat_color[cat] = tuple(int(v) for v in spec["color"])

        # 4) style B: one shared bank of glyphs for every cell
        unified_idx = None
        if style.get("object_words") == "unified":
            uw = style.get("unified_words", ["文"])
            unified_idx = np.array([intern(c) for c in uw], dtype=np.int32)

        # glyphs named by the luma-band rules must be interned too
        for _b in cfg.get("typeset", {}).get("luma_bands", {}).get("bands", []):
            for _w in _b.get("words", []):
                intern(_w)
        # ...and every phrase the action registry can draw.  Reading this from
        # the registry (not from a fixed pair of key names) is what keeps a new
        # action from silently rendering nothing: a glyph that is not interned
        # makes text_glyphs() raise KeyError, which the caller swallows as None.
        _act = cfg.get("action", {})
        _texts = [str(_act.get(_k, "")) for _k in ("shake_text", "nod_text")]
        for _spec in (_act.get("kinds") or {}).values():
            if isinstance(_spec, dict):
                _texts.append(str(_spec.get("text", "")))
        for _t in _texts:
            for _ch in _t:
                intern(_ch)

        font_key = [font_key_for(c) for c in symbols]

        return cls(
            symbols="".join(symbols),
            font_key=font_key,
            ramp_idx=ramp_idx,
            edge_idx=edge_idx,
            cat_words=cat_words,
            cat_color=cat_color,
            class_to_cat=cfg["classes"],
            style=style,
            ramp_name=ramp_name,
            unified_idx=unified_idx,
            ramps=all_ramps,
            _lookup=lookup,
        )

    # -- helpers ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.symbols)

    def index(self, ch: str) -> int:
        return self._lookup[ch]

    def category_of(self, class_name: str) -> str:
        return self.class_to_cat.get(class_name, "default")

    def color_of(self, cat: str) -> tuple:
        return self.cat_color.get(cat, self.cat_color["default"])

    @property
    def n_categories(self) -> int:
        return len(self.cat_words)

    def category_list(self) -> List[str]:
        return list(self.cat_words.keys())


def deep_merge(base: dict, over: dict) -> dict:
    """Recursively merge `over` into `base` (dicts merge, everything else replaces).

    Lets a variant live as a tiny overlay file instead of a forked copy of the
    whole config, so the main tree and the fork cannot drift apart.
    """
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str, overlay: str | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if overlay:
        with open(overlay, "r", encoding="utf-8") as fh:
            cfg = deep_merge(cfg, json.load(fh))
    # sanity: every class maps to a known category, else fall back to default
    known = set(cfg["categories"])
    for cls_name, cat in list(cfg["classes"].items()):
        if cat not in known:
            cfg["classes"][cls_name] = "default"
    return cfg


DEFAULT_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "vocab.json"
)


if __name__ == "__main__":  # tiny self-check
    cs = CharSet.build(load_config(DEFAULT_CONFIG), "semantic")
    print("glyphs:", len(cs), repr(cs.symbols))
    print("ramp:", "".join(cs.symbols[i] for i in cs.ramp_idx))
    print("cats:", cs.category_list())
