"""
orthography.py — Emergent Writing System Layer, Typology Economics,
Script Borrowing (Acrophony & Coptic-Style Substrate Patching),
Silent-Letter Orthographic Depth, and Sentence Calligraphy.
Designed to interface with EvoLangDiff (Word, Phoneme, phonetics.py) or run standalone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence
import numpy as np

from graphemics import (
    DuctusProfile,
    Glyph,
    MediumType,
    adapt_glyph_to_ductus,
    codify_script,
    differentiate_glyph,
    glyph_to_svg_elements,
    make_proto_pictograms,
    sample_stroke_points,
    script_change_step,
)

TypologyType = Literal["logosyllabic", "syllabary", "abjad", "abugida", "alphabet"]
DEFAULT_VOWELS = {"a", "e", "i", "o", "u", "æ", "ɪ", "ʊ", "ɛ", "ɔ", "ə", "ɑ", "y", "ø"}


# -----------------------------------------------------------------------------
# 1. EMERGENT TYPOLOGY ECONOMICS
# -----------------------------------------------------------------------------

def select_emergent_typology(
    vocab_size: int,
    syllable_complexity: float,
    vowel_load: float,
    ritual_focus: float,
    mercantile_focus: float,
    has_phonographic_donor: bool,
) -> tuple[TypologyType, dict[TypologyType, float]]:
    """
    Selects the lowest-cost typology from:
      L_ortho = alpha_mem * |G| + beta_write * E[signs/word] + gamma_ambig * H(Word | Written)
    """
    alpha_mem = 0.014 + 0.032 * mercantile_focus - 0.008 * ritual_focus
    beta_write = 0.45 + 0.90 * mercantile_focus
    gamma_ambig = 1.65 + 1.45 * (1.0 - ritual_focus * 0.5)

    g_log = min(vocab_size, 40 + 0.45 * vocab_size) + (18 if has_phonographic_donor else 0)
    w_log, h_log = 1.35, (0.12 if vocab_size < 120 else 0.25)

    g_syl = 28.0 + 58.0 * syllable_complexity
    w_syl = 2.45 + 0.85 * syllable_complexity
    h_syl = 0.10 + 1.25 * syllable_complexity

    g_abj, w_abj = 20.0, 2.15
    h_abj = 0.14 + 1.75 * vowel_load

    g_abg = 26.0 + 42.0 * max(0.0, syllable_complexity - 0.35)
    w_abg = 2.45 + 2.15 * (syllable_complexity ** 1.5)
    h_abg = 0.08 + 0.24 * syllable_complexity

    g_alp, w_alp, h_alp = 26.0 + 6.0 * vowel_load, 3.25, 0.04

    costs: dict[TypologyType, float] = {
        "logosyllabic": alpha_mem * g_log + beta_write * w_log + gamma_ambig * h_log + (2.5 if has_phonographic_donor else 0.0),
        "syllabary":    alpha_mem * g_syl + beta_write * w_syl + gamma_ambig * h_syl,
        "abjad":        alpha_mem * g_abj + beta_write * w_abj + gamma_ambig * h_abj,
        "abugida":      alpha_mem * g_abg + beta_write * w_abg + gamma_ambig * h_abg + (0.9 if not has_phonographic_donor else 0.0),
        "alphabet":     alpha_mem * g_alp + beta_write * w_alp + gamma_ambig * h_alp + (1.2 if not has_phonographic_donor else 0.0),
    }
    winner = min(costs, key=lambda k: costs[k])
    return winner, {k: round(v, 2) for k, v in costs.items()}


# -----------------------------------------------------------------------------
# 2. SCRIPT LAYER & ORTHOGRAPHIC MAPPING
# -----------------------------------------------------------------------------

@dataclass
class SpelledToken:
    glyph: Glyph
    role: str                    # "LOG" | "DET" | "REB" | "SYLL" | "CAP" | "PHON" | "ABJAD" | "MATER"
    tag: str
    above_mark: str | None = None
    below_mark: str | None = None


@dataclass
class ScriptLayer:
    name: str
    typology: TypologyType
    medium: MediumType
    direction: Literal["LTR", "RTL", "TTB"]
    conservativeness: float
    ductus: DuctusProfile
    glyphs: dict[int, Glyph]
    codified_epoch: int = 0
    lex_map: dict[int | str, list[tuple[int, str]]] = field(default_factory=dict)
    syll_map: dict[str, int] = field(default_factory=dict)
    phon_map: dict[str, int] = field(default_factory=dict)
    accent_map: dict[str, str] = field(default_factory=dict)
    frozen_spellings: dict[int | str, list[str]] = field(default_factory=dict)
    secondary_glyphs: dict[int, Glyph] = field(default_factory=dict)  # Bicameral Capitals
    word_divider: str = "dot"
    show_abjad_points: bool = True

    def evolve_step(self, rng: np.random.Generator, k_proposals: int = 1) -> dict:
        return script_change_step(
            list(self.glyphs.values()), self.ductus, self.medium, rng,
            conservativeness=self.conservativeness, k_proposals=k_proposals,
        )

    def codify(self, epoch: int, rng: np.random.Generator, sweeps: int = 16) -> None:
        codify_script(list(self.glyphs.values()), self.medium, self.ductus, rng=rng, sweeps=sweeps)
        self.codified_epoch = epoch

    def record_frozen_spelling(self, key: int | str, ipa_segments: Sequence[str]) -> None:
        self.frozen_spellings[key] = list(ipa_segments)


# -----------------------------------------------------------------------------
# 3. PRISTINE GENESIS & CROSS-SCRIPT BORROWING (ACROPHONY + SUBSTRATE PATCH)
# -----------------------------------------------------------------------------

def create_pristine_script(
    name: str,
    medium: MediumType,
    seed_concepts: dict[str, tuple[list[str], bool]],  # concept -> (ipa_segs, is_concrete)
    rng: np.random.Generator,
    ritual_focus: float = 0.70,
    mercantile_focus: float = 0.35,
    epoch: int = 0,
) -> ScriptLayer:
    typ, _ = select_emergent_typology(
        vocab_size=max(35, len(seed_concepts) * 3),
        syllable_complexity=0.45,
        vowel_load=0.55,
        ritual_focus=ritual_focus,
        mercantile_focus=mercantile_focus,
        has_phonographic_donor=False,
    )
    ductus = DuctusProfile.for_medium(medium, ritual_focus=ritual_focus, mercantile_focus=mercantile_focus)
    proto = make_proto_pictograms()
    glyphs = {g.id: adapt_glyph_to_ductus(g, medium, ductus, strength=0.80) for g in proto}
    by_lbl = {g.label: g.id for g in proto}

    lex_map: dict[int | str, list[tuple[int, str]]] = {}
    syll_map: dict[str, int] = {}
    phon_map: dict[str, int] = {}

    for concept, (segs, is_conc) in seed_concepts.items():
        if concept in by_lbl:
            gid = by_lbl[concept]
            lex_map[concept] = [(gid, "LOG")]
            if segs:
                phon_map.setdefault(segs[0], gid)
                cv = (segs[0] + segs[1]) if (len(segs) >= 2 and segs[1] in DEFAULT_VOWELS) else segs[0]
                syll_map.setdefault(cv, gid)
        elif not is_conc:
            # Rebus fallback for abstract concepts
            fallback_id = next(iter(glyphs))
            lex_map[concept] = [(by_lbl.get("PERSON", fallback_id), "DET"), (by_lbl.get("SUN", fallback_id), "REB")]

    layer = ScriptLayer(
        name=name, typology=typ, medium=medium, direction="RTL" if medium == "clay" else "LTR",
        conservativeness=0.55, ductus=ductus, glyphs=glyphs, codified_epoch=epoch,
        lex_map=lex_map, syll_map=syll_map, phon_map=phon_map,
        word_divider="bar" if medium == "clay" else "dot",
    )
    for concept, (segs, _) in seed_concepts.items():
        layer.record_frozen_spelling(concept, segs)
    return layer


def borrow_script(
    name: str,
    donor: ScriptLayer,
    target_medium: MediumType,
    recipient_phonemes: Sequence[str],
    substrate_concepts: dict[str, tuple[str, str]],   # missing_phoneme -> (proto_icon_label, stratum_tag)
    typology: TypologyType,
    rng: np.random.Generator,
    ritual_focus: float = 0.50,
    mercantile_focus: float = 0.70,
    direction: Literal["LTR", "RTL", "TTB"] = "LTR",
    epoch: int = 0,
    bicameral_caps: bool = False,
    headline_bar: float = 0.0,
) -> ScriptLayer:
    """
    Borrow a donor script via Acrophony, assimilate shapes to target medium/DuctusProfile,
    and patch missing recipient phonemes using Best-of-16 tournament substrate glyphs (Coptic model!).
    """
    ductus = DuctusProfile.for_medium(target_medium, ritual_focus=ritual_focus, mercantile_focus=mercantile_focus)
    if headline_bar > 0.0:
        ductus.ligature_bar = headline_bar
        ductus.frame_style = "top_roof"

    new_glyphs: dict[int, Glyph] = {}
    sec_caps: dict[int, Glyph] = {}
    phon_map: dict[str, int] = {}

    for phon, donor_gid in donor.phon_map.items():
        if donor_gid in donor.glyphs:
            if donor_gid not in new_glyphs:
                g_new = adapt_glyph_to_ductus(donor.glyphs[donor_gid], target_medium, ductus, strength=0.82)
                g_new.label = phon
                new_glyphs[donor_gid] = g_new
                if bicameral_caps:
                    sec_caps[donor_gid] = donor.glyphs[donor_gid].copy()
            phon_map[phon] = donor_gid

    proto_by_lbl = {g.label: g for g in make_proto_pictograms()}
    next_id = max(new_glyphs.keys(), default=100) + 100

    # Patch missing recipient phonemes (Coptic retained substrate glyphs via Best-of-16 tournament!)
    for phon in recipient_phonemes:
        if phon in phon_map:
            continue
        if phon in substrate_concepts:
            src_lbl, _ = substrate_concepts[phon]
            seed_g = proto_by_lbl.get(src_lbl, next(iter(proto_by_lbl.values())))
            sub_g = differentiate_glyph(seed_g, list(new_glyphs.values()), target_medium, ductus, rng, k_candidates=16)
            sub_g = Glyph(next_id, phon, sub_g.strokes, usage_frequency=2.4)
            new_glyphs[next_id] = sub_g
            phon_map[phon] = next_id
            next_id += 1
        elif new_glyphs:
            # Polyphonic fallback onto nearest existing glyph
            phon_map[phon] = next(iter(new_glyphs.keys()))

    return ScriptLayer(
        name=name, typology=typology, medium=target_medium, direction=direction,
        conservativeness=0.45, ductus=ductus, glyphs=new_glyphs, codified_epoch=epoch,
        phon_map=phon_map, secondary_glyphs=sec_caps,
        word_divider="space" if headline_bar > 0.4 else "dot",
    )


# -----------------------------------------------------------------------------
# 4. SPELLING ENGINE (LOGOSYLLABIC / SYLLABARY / ABJAD / ABUGIDA / ALPHABET)
# -----------------------------------------------------------------------------

def _make_diacritic_glyph(kind: str, ductus: DuctusProfile) -> Glyph:
    spd, itn, nib = ductus.mean_speed, ductus.mean_intensity * 0.85, ductus.nib_angle
    if kind == "acute":
        S = np.array([[0.42, 0.72, 0.22, -0.34, 0.0, spd, itn, 1.0, nib]], dtype=np.float32)
    elif kind == "grave":
        S = np.array([[0.36, 0.38, 0.22,  0.34, 0.0, spd, itn, 1.0, nib]], dtype=np.float32)
    elif kind == "macron":
        S = np.array([[0.28, 0.56, 0.44,  0.00, 0.0, spd, itn, 1.0, nib]], dtype=np.float32)
    elif kind == "hook_up":
        S = np.array([[0.32, 0.74, 0.34, -0.32, 0.85 * math.pi, spd, itn, 1.0, nib]], dtype=np.float32)
    elif kind == "hook_down":
        S = np.array([[0.32, 0.32, 0.34,  0.32, -0.85 * math.pi, spd, itn, 1.0, nib]], dtype=np.float32)
    elif kind == "virama":
        S = np.array([[0.34, 0.36, 0.34,  0.26, 0.0, spd, itn, 1.0, nib]], dtype=np.float32)
    elif kind == "cedilla":
        S = np.array([[0.46, 0.25, 0.14,  0.36, 0.75 * math.pi, spd, itn, 1.0, nib]], dtype=np.float32)
    else:
        S = np.array([[0.50, 0.50, 0.16,  0.16, 2.0 * math.pi, 0.05, itn, 1.0, nib]], dtype=np.float32)
    return Glyph(999, kind, S)


def spell_segments(
    key: int | str,
    spoken_segments: Sequence[str],
    layer: ScriptLayer,
    is_proper_or_initial: bool = False,
) -> tuple[list[SpelledToken], str, float]:
    """
    Spell any word (by Word.id or concept key + spoken IPA segments) under `layer`.
    Computes live `orthographic_depth` against frozen historical spellings.
    """
    frozen_segs = layer.frozen_spellings.get(key, list(spoken_segments))

    m, n = len(frozen_segs), len(spoken_segments)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (0 if frozen_segs[i - 1] == spoken_segments[j - 1] else 1))
    depth = min(1.0, dp[m][n] / max(1, m))

    if layer.typology == "logosyllabic" and key in layer.lex_map:
        tokens = [SpelledToken(layer.glyphs[gid], role, f"{layer.glyphs[gid].label}({role})") for gid, role in layer.lex_map[key]]
        return tokens, "+".join(t.tag for t in tokens), depth

    if layer.typology in ("syllabary", "logosyllabic"):
        tokens, tags = [], []
        i = 0
        while i < len(frozen_segs):
            s0 = frozen_segs[i]
            if s0 not in DEFAULT_VOWELS and i + 1 < len(frozen_segs) and frozen_segs[i + 1] in DEFAULT_VOWELS:
                cv = s0 + frozen_segs[i + 1]
                gid = layer.syll_map.get(cv) or layer.syll_map.get(s0 + "a") or next(iter(layer.glyphs))
                tokens.append(SpelledToken(layer.glyphs[gid], "SYLL", f"⟨{cv}⟩"))
                tags.append(f"⟨{cv}⟩")
                i += 2
            elif s0 not in DEFAULT_VOWELS:
                cv = s0 + "a"
                if cv in layer.syll_map and i == 0:
                    tokens.append(SpelledToken(layer.glyphs[layer.syll_map[cv]], "SYLL", f"⟨{cv}⟩"))
                    tags.append(f"⟨{cv}⟩")
                else:
                    tags.append(f"({s0}→Ø)")
                i += 1
            else:
                gid = layer.syll_map.get(s0) or next(iter(layer.glyphs))
                tokens.append(SpelledToken(layer.glyphs[gid], "SYLL", f"⟨{s0}⟩"))
                tags.append(f"⟨{s0}⟩")
                i += 1
        return tokens, "·".join(tags), depth

    if layer.typology == "abjad":
        tokens, tags = [], []
        i = 0
        while i < len(frozen_segs):
            s = frozen_segs[i]
            if s in DEFAULT_VOWELS:
                if i == len(frozen_segs) - 1:
                    mater = "w" if s in ("u", "o", "ʊ", "ɔ") else "j"
                    gid = layer.phon_map.get(mater, next(iter(layer.glyphs)))
                    tokens.append(SpelledToken(layer.glyphs[gid], "MATER", f"{mater}({s})"))
                    tags.append(f"{mater}({s})")
                elif tokens and layer.show_abjad_points:
                    tokens[-1].above_mark = "dot" if s in ("a", "æ", "ɑ") else ("acute" if s in ("i", "ɪ", "e", "ɛ") else None)
                    tokens[-1].below_mark = "dot" if s in ("u", "o", "ʊ", "ɔ") else None
                i += 1
            else:
                gid = layer.phon_map.get(s, next(iter(layer.glyphs)))
                tokens.append(SpelledToken(layer.glyphs[gid], "ABJAD", s.upper()))
                tags.append(s.upper())
                i += 1
        return tokens, "·".join(tags), depth

    if layer.typology == "abugida":
        tokens, tags = [], []
        i = 0
        while i < len(frozen_segs):
            s = frozen_segs[i]
            if s not in DEFAULT_VOWELS:
                gid = layer.phon_map.get(s, next(iter(layer.glyphs)))
                g = layer.glyphs[gid]
                if i + 1 < len(frozen_segs) and frozen_segs[i + 1] in DEFAULT_VOWELS:
                    v = frozen_segs[i + 1]
                    if v in ("a", "æ", "ɑ"):
                        tokens.append(SpelledToken(g, "PHON", f"{s}[a]"))
                        tags.append(f"{s}[a]")
                    elif v in ("i", "ɪ", "e", "ɛ"):
                        tokens.append(SpelledToken(g, "PHON", f"{s}+{v}", above_mark="hook_up"))
                        tags.append(f"{s}+{v}̂")
                    else:
                        tokens.append(SpelledToken(g, "PHON", f"{s}+{v}", below_mark="hook_down"))
                        tags.append(f"{s}+{v}̦")
                    i += 2
                else:
                    tokens.append(SpelledToken(g, "PHON", f"{s}ْ", below_mark="virama"))
                    tags.append(f"{s}ْ")
                    i += 1
            else:
                gid = layer.phon_map.get("a", next(iter(layer.glyphs)))
                ab = "hook_up" if s in ("i", "ɪ", "e", "ɛ") else None
                bl = "hook_down" if s in ("u", "o", "ʊ", "ɔ") else None
                tokens.append(SpelledToken(layer.glyphs[gid], "PHON", f"ʔ+{s}", above_mark=ab, below_mark=bl))
                tags.append(f"ʔ+{s}")
                i += 1
        return tokens, "·".join(tags), depth

    # Alphabet (handles Bicameral Capitals, Accents & Silent Letters)
    tokens, tags = [], []
    spoken_pool = list(spoken_segments)
    for idx, seg in enumerate(frozen_segs):
        gid = layer.phon_map.get(seg, next(iter(layer.glyphs)))
        if idx == 0 and is_proper_or_initial and gid in layer.secondary_glyphs:
            g, role = layer.secondary_glyphs[gid], "CAP"
        else:
            g, role = layer.glyphs[gid], "PHON"

        if seg in spoken_pool:
            spoken_pool.remove(seg)
            is_silent = False
        else:
            shifted = (
                (seg == "k" and "t͡ʃ" in spoken_pool)
                or (seg == "a" and "æ" in spoken_pool)
                or (seg == "i" and "ɪ" in spoken_pool)
                or (seg == "b" and "v" in spoken_pool)
            )
            is_silent = not shifted

        acc = layer.accent_map.get(seg)
        ab = acc if acc in ("acute", "grave", "macron", "dot") else None
        bl = acc if acc == "cedilla" else None
        tag = f"{seg}→Ø" if is_silent else (f"{seg}́" if acc else seg)
        tokens.append(SpelledToken(g, role, tag, above_mark=ab, below_mark=bl))
        tags.append(tag)

    return tokens, "·".join(tags), depth


def render_sentence_svg(
    words: list[tuple[int | str, Sequence[str], bool]],  # [(key, spoken_segments, is_proper_or_initial)]
    layer: ScriptLayer,
    ox: float,
    oy: float,
    glyph_sz: float = 40.0,
) -> tuple[list[str], str, str, float]:
    elems: list[str] = []
    word_tokens: list[list[SpelledToken]] = []
    breakdowns, ipas, depths = [], [], []

    for key, spoken, is_prop in words:
        toks, b_str, d_val = spell_segments(key, spoken, layer, is_prop)
        word_tokens.append(toks)
        breakdowns.append(b_str)
        ipas.append("".join(spoken))
        depths.append(d_val)

    step_x = glyph_sz * (0.86 if layer.medium == "paper" else 0.96)
    word_gap = glyph_sz * 0.56
    total_w = sum(len(w) for w in word_tokens) * step_x + max(0, len(word_tokens) - 1) * word_gap

    if layer.direction == "RTL":
        cur_x = ox + max(660.0, total_w + 20.0) - step_x
        dir_sign = -1.0
    else:
        cur_x, dir_sign = ox, 1.0
    cur_y = oy

    for w_idx, w_toks in enumerate(word_tokens):
        word_start_x = cur_x
        prev_end: tuple[float, float] | None = None

        for g_idx, tok in enumerate(w_toks):
            gx, gy = cur_x, cur_y
            sz = glyph_sz * 0.78 if tok.role == "DET" else glyph_sz
            y_off = (glyph_sz - sz) * 0.5
            color = (
                "#7a3e26" if tok.role == "DET"
                else ("#1a3a5c" if tok.role == "CAP"
                else ("#4b5d46" if tok.role == "MATER" else "#1c1814"))
            )
            elems.extend(glyph_to_svg_elements(tok.glyph, gx, gy + y_off, sz, layer.medium, color=color))

            if tok.above_mark:
                m_g = _make_diacritic_glyph(tok.above_mark, layer.ductus)
                m_col = "#9c3d28" if layer.typology == "abjad" else color
                elems.extend(glyph_to_svg_elements(m_g, gx + sz * 0.15, gy - sz * 0.24, sz * 0.55, layer.medium, color=m_col))
            if tok.below_mark:
                m_g = _make_diacritic_glyph(tok.below_mark, layer.ductus)
                m_col = "#9c3d28" if layer.typology in ("abjad", "abugida") else color
                elems.extend(glyph_to_svg_elements(m_g, gx + sz * 0.18, gy + sz * 0.68, sz * 0.52, layer.medium, color=m_col))

            p_start = sample_stroke_points(tok.glyph.strokes[0], n_samples=2)[0]
            p_end = sample_stroke_points(tok.glyph.strokes[-1], n_samples=2)[-1]
            if layer.medium == "paper" and layer.ductus.ligature_bar < 0.40 and g_idx > 0 and prev_end is not None:
                sx_next, sy_next = gx + float(p_start[0]) * sz, gy + y_off + float(p_start[1]) * sz
                if math.hypot(sx_next - prev_end[0], sy_next - prev_end[1]) < glyph_sz * 0.85:
                    elems.append(
                        f'<path d="M {prev_end[0]:.1f} {prev_end[1]:.1f} '
                        f'Q {(prev_end[0] + sx_next) * 0.5:.1f} {gy + glyph_sz * 0.84:.1f} {sx_next:.1f} {sy_next:.1f}" '
                        f'fill="none" stroke="{color}" stroke-width="1.3" opacity="0.58" />'
                    )
            prev_end = (gx + float(p_end[0]) * sz, gy + y_off + float(p_end[1]) * sz)
            cur_x += dir_sign * step_x

        if layer.ductus.ligature_bar > 0.45 and len(w_toks) > 0:
            x_min = min(word_start_x, cur_x - dir_sign * step_x) + glyph_sz * 0.10
            x_max = max(word_start_x, cur_x - dir_sign * step_x) + glyph_sz * 0.88
            bar_y = cur_y + glyph_sz * 0.18
            elems.append(
                f'<line x1="{x_min:.1f}" y1="{bar_y:.1f}" x2="{x_max:.1f}" y2="{bar_y:.1f}" '
                f'stroke="#1c1814" stroke-width="2.5" stroke-linecap="round" />'
            )

        if w_idx < len(word_tokens) - 1:
            div_x = (
                cur_x + 0.5 * (word_gap - (step_x - glyph_sz))
                if dir_sign > 0
                else cur_x + 0.5 * (step_x + glyph_sz - word_gap)
            )
            if layer.word_divider == "bar":
                elems.append(
                    f'<line x1="{div_x:.1f}" y1="{cur_y + glyph_sz * 0.22:.1f}" '
                    f'x2="{div_x:.1f}" y2="{cur_y + glyph_sz * 0.78:.1f}" stroke="#8c7a64" stroke-width="1.8" />'
                )
            elif layer.word_divider == "dot":
                elems.append(f'<circle cx="{div_x:.1f}" cy="{cur_y + glyph_sz * 0.50:.1f}" r="2.2" fill="#8c7a64" />')
            cur_x += dir_sign * word_gap

    return elems, " / ".join(ipas), "  |  ".join(breakdowns), (float(np.mean(depths)) if depths else 0.0)