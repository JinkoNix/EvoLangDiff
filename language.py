"""
language.py — Speech Community Container, Typological Profile, and Inventory Statistics.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import NamedTuple, Sequence
import numpy as np

from phonetics import (
    REST_POSTURE,
    ambient_noise,
    readout_batch,
    sensory_distance,
    trajectory_distance,
    word_energy,
    _ATTRACTOR_MATRIX,
    _ATTRACTOR_SYMBOLS,
    _C_IDX,
    _V_IDX,
    _VOWEL_SET,
)
from word import Phoneme, Word

_NONPULMONIC_CHARS = ("ʼ", "ɓ", "ɗ", "ᶑ", "ʄ", "ɠ", "ʛ", "ʘ", "ǀ", "ǃ", "ǂ", "ǁ")
_NONPULM_MASK = np.array([any(ch in sym for ch in _NONPULMONIC_CHARS) for sym in _ATTRACTOR_SYMBOLS], dtype=bool)
_TONE_STRIP = str.maketrans("", "", "ː˥˦˧˨˩")


def inventory_counts(words: Sequence) -> np.ndarray:
    gs = [p.g for w in words for p in w.phonemes]
    if not gs:
        return np.zeros(len(_ATTRACTOR_SYMBOLS), dtype=np.float32)
    fs = [float(getattr(w, "usage_frequency", 1.0)) for w in words for _ in w.phonemes]
    return np.bincount(
        readout_batch(np.asarray(gs, dtype=np.float32)),
        weights=np.asarray(fs, dtype=np.float32),
        minlength=len(_ATTRACTOR_SYMBOLS),
    ).astype(np.float32)


def inventory_size(words: Sequence, min_share: float = 0.01) -> dict[str, int]:
    n = inventory_counts(words)
    tot = float(n.sum())
    if tot <= 0.0:
        return {"vowels": 0, "consonants": 0, "nonpulmonic": 0, "total": 0}
    keep = (n / tot) >= min_share
    v = int(np.sum(keep[_V_IDX]))
    c = int(np.sum(keep[_C_IDX]))
    non_p = int(np.sum(keep & _NONPULM_MASK))
    return {"vowels": v, "consonants": c, "nonpulmonic": non_p, "total": v + c}


def cluster_contrastive_phonemes(words: Sequence, min_share: float = 0.01) -> tuple[list[str], list[str]]:
    v_usage: dict[str, float] = Counter()
    c_usage: dict[str, float] = Counter()

    for w in words:
        u = float(getattr(w, "usage_frequency", 1.0))
        for p in w.phonemes:
            clean = p.ipa.translate(_TONE_STRIP)
            if p.is_vowel:
                v_usage[clean] += u
            else:
                c_usage[clean] += u

    v_tot = sum(v_usage.values()) or 1.0
    c_tot = sum(c_usage.values()) or 1.0
    vowels = [s for s, u in v_usage.most_common() if (u / v_tot) >= min_share]
    consonants = [s for s, u in c_usage.most_common() if (u / c_tot) >= min_share]
    return vowels, consonants


class LanguageProfile(NamedTuple):
    name: str
    head_directionality: float = 0.50
    synthesis_index: float = 0.50
    syllable_complexity: float = 0.50
    max_transition_cost: float = 3.00
    acoustic_roughness: float = 0.50
    alignment: str = "nominative_accusative"
    metrical_bias: float = 0.50

    @property
    def dominant_word_order(self) -> str:
        h = self.head_directionality
        p_sov = math.exp(-6.0 * (h - 0.15) ** 2)
        p_svo = math.exp(-6.0 * (h - 0.50) ** 2)
        p_vso = math.exp(-6.0 * (h - 0.85) ** 2)
        return max((("SOV", p_sov), ("SVO", p_svo), ("VSO", p_vso)), key=lambda x: x[1])[0]


class Language:
    def __init__(
        self,
        name: str,
        profile: LanguageProfile | None = None,
        population: float = 0.50,
    ):
        self.name = name
        self.profile = profile or LanguageProfile(name=f"{name} Profile")
        self.population = float(population)
        self.words: dict[int, Word] = {}
        self.cultural_attention: list[float] = [1.0] * 7
        self._cached_grammar_paradigm = None

    def add_word(self, word: Word) -> Word:
        self.words[word.id] = word
        return word

    def extract_phonemic_inventory(self, paradigm=None) -> tuple[list[str], list[str]]:
        cohort: list[Word] = list(self.words.values())
        if paradigm:
            grammatical_boosts = (
                (paradigm.spatial_operators, 18.0),
                (paradigm.temporal_operators, 16.0),
                (paradigm.pronouns.values(), 15.0),
                (paradigm.digits.values(), 12.0),
                (paradigm.articles.values(), 14.0),
                (paradigm.number_operators.values(), 14.0),
            )
            for ops, boost in grammatical_boosts:
                for op in ops:
                    if op:
                        w_op = op.copy()
                        w_op.usage_frequency = boost
                        cohort.append(w_op)

        return cluster_contrastive_phonemes(cohort)


def _as_np_rng(rng) -> np.random.Generator:
    if hasattr(rng, "integers"):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if hasattr(rng, "getrandbits"):
        return np.random.default_rng(rng.getrandbits(32))
    return np.random.default_rng()


def sound_change_step(
    words: list,
    rng,
    T: float = 0.05,
    p_merge: float = 0.12,
    p_cond: float = 0.42,
    p_erode: float = 0.08,
    env=None,
    profile=None,
    lam_conf: float = 1.0,
    n_words_eval: int = 48,
    n_ref: int = 24,
    conf_scale: float = 28.0,
    shift_sigma: float = 0.020,
    ctx_sigma: float = 0.55,
    **kwargs,
) -> dict:
    """Metropolis-Hastings diachronic step: mergers, conditioned drift, unconditioned drift, and word erosion."""
    rng = _as_np_rng(rng)
    env_fn = env if callable(env) else (lambda _w: env)
    eff_conf_scale = conf_scale * (0.85 + 0.45 * math.log1p(len(words) / 40.0))

    erodible = [wi for wi, w in enumerate(words) if len(w.phonemes) >= 3]
    if erodible and rng.random() < p_erode:
        wi = int(rng.choice(erodible))
        w = words[wi]
        phs = list(w.phonemes)
        cands = [j for j in range(1, len(phs)) if any(p.is_vowel for k, p in enumerate(phs) if k != j)]
        if cands:
            drop_j = int(rng.choice(cands))
            ref_idx = rng.choice(len(words), size=min(n_ref, len(words)), replace=False)
            ref_words = [words[i] for i in ref_idx if words[i] is not w and len(words[i].phonemes) > 0]
            env_w = env_fn(w)
            sigma = 0.38 + 0.45 * ambient_noise(env_w)
            inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
            w_freq = float(getattr(w, "usage_frequency", 1.0))

            def erode_energy() -> float:
                e_t = w_freq * word_energy(w, profile=profile, env=env_w)
                if not ref_words:
                    return e_t
                ga = w.tensor[:, :9]
                conf = 0.0
                for rw in ref_words:
                    d_sem = float(w.vector.distance_to(rw.vector)) if hasattr(w, "vector") and hasattr(rw, "vector") else 1.0
                    s_ij = 1.0 - math.exp(-((d_sem / 0.35) ** 2))
                    if s_ij > 1e-3:
                        dw = trajectory_distance(ga, rw.tensor[:, :9])
                        conf += s_ij * float(getattr(rw, "usage_frequency", 1.0)) * math.exp(-(dw * dw) * inv_2sig2)
                return e_t + lam_conf * eff_conf_scale * w_freq * (conf / max(1, len(ref_words)))

            e0 = erode_energy()
            new_phs = [p.drift() for p in (phs[:drop_j] + phs[drop_j + 1 :])]
            drop_p = phs[drop_j]
            if drop_j > 0 and new_phs[drop_j - 1].is_vowel:
                v_old = new_phs[drop_j - 1]
                g_v = v_old.g.copy()
                pert = 0.40 - float(drop_p.g[7])
                g_v[7] = float(np.clip(g_v[7] + 0.35 * pert, 0.0, 1.0))
                g_v[8] = float(np.clip(g_v[8] + 0.30 * pert, 0.0, 1.0))
                new_phs[drop_j - 1] = Phoneme(g_v, duration=min(2.0, v_old.duration * 1.15))
            elif drop_j < len(new_phs) and new_phs[drop_j].is_vowel:
                v_old = new_phs[drop_j]
                g_v = v_old.g.copy()
                g_v[7] = float(np.clip(g_v[7] + 0.40 * (float(drop_p.g[7]) - 0.40), 0.0, 1.0))
                new_phs[drop_j] = Phoneme(g_v, duration=v_old.duration)

            w.phonemes = new_phs
            e1 = erode_energy()
            dE = e1 - e0
            accept = dE <= 0.0 or rng.random() < math.exp(-dE / max(T, 1e-6))
            if not accept:
                w.phonemes = phs
            return {
                "accepted": bool(accept), "kind": "erode", "symbol": phs[drop_j].ipa,
                "target": None, "n_tokens": 1, "n_words": 1, "dE": float(dE),
                "mutated_ids": {w.id} if accept else set(),
            }

    refs, gs, fs = [], [], []
    for wi, w in enumerate(words):
        fw = float(getattr(w, "usage_frequency", 1.0))
        for pi, p in enumerate(w.phonemes):
            refs.append((wi, pi))
            gs.append(p.g)
            fs.append(fw)
    if not gs:
        return {"accepted": False, "kind": "none", "mutated_ids": set()}

    G = np.array(gs, dtype=np.float32)
    F = np.array(fs, dtype=np.float32)
    sym = readout_batch(G)
    counts = np.bincount(sym, weights=F, minlength=len(_ATTRACTOR_SYMBOLS)).astype(np.float32)
    active_syms = np.flatnonzero(counts > 0)

    s = int(rng.choice(active_syms)) if (rng.random() < 0.50 and len(active_syms) > 0) else int(sym[int(rng.integers(len(G)))])
    members = np.flatnonzero(sym == s)
    env_ref = env_fn(words[refs[int(members[0])][0]])
    sigma = 0.38 + 0.45 * ambient_noise(env_ref)

    s_is_vowel = _ATTRACTOR_SYMBOLS[s] in _VOWEL_SET
    pool = _V_IDX if s_is_vowel else _C_IDX
    cand_active = pool[(pool != s) & (counts[pool] > 0)]

    roll = rng.random()
    target = None
    if roll < p_merge and len(cand_active) > 0:
        d = sensory_distance(_ATTRACTOR_MATRIX[s][None, :], _ATTRACTOR_MATRIX[cand_active])
        order = np.argsort(d)[:4]
        pr = np.exp(-d[order])
        pr /= pr.sum()
        t = int(cand_active[order[int(rng.choice(len(order), p=pr))]])
        G_new = np.clip(G[members] + (_ATTRACTOR_MATRIX[t] - _ATTRACTOR_MATRIX[s])[None, :], 0.0, 1.0).astype(np.float32)
        kind, target = "merge", _ATTRACTOR_SYMBOLS[t]

    elif roll < (p_merge + p_cond) and len(members) >= 2:
        k0 = int(members[int(rng.integers(len(members)))])
        wi0, pi0 = refs[k0]
        ph0 = words[wi0].phonemes
        prev0 = ph0[pi0 - 1].g if pi0 > 0 else REST_POSTURE
        next0 = ph0[pi0 + 1].g if (pi0 + 1) < len(ph0) else REST_POSTURE

        prev_mat = np.empty((len(members), 9), dtype=np.float32)
        next_mat = np.empty((len(members), 9), dtype=np.float32)
        coart = np.zeros((len(members), 9), dtype=np.float32)
        for m_i, k in enumerate(members):
            wi, pi = refs[k]
            phs = words[wi].phonemes
            pg = phs[pi - 1].g if pi > 0 else REST_POSTURE
            ng = phs[pi + 1].g if (pi + 1) < len(phs) else REST_POSTURE
            prev_mat[m_i], next_mat[m_i] = pg, ng
            coart[m_i] = 0.022 * ((pg - G[k]) + (ng - G[k]))

        w_ctx = np.exp(-(
            (sensory_distance(prev_mat, prev0[None, :]) ** 2 + sensory_distance(next_mat, next0[None, :]) ** 2)
            / (2.0 * ctx_sigma ** 2)
        ))
        keep = w_ctx > 0.18
        if not np.any(keep):
            keep[0] = True
        members = members[keep]
        noise = shift_sigma * rng.normal(0.0, 1.0, size=(len(members), 9)).astype(np.float32)
        G_new = np.clip(G[members] + w_ctx[keep][:, None] * (coart[keep] + noise), 0.0, 1.0).astype(np.float32)
        kind = "conditioned"

    else:
        shift = (shift_sigma * rng.normal(0.0, 1.0, size=9)).astype(np.float32)[None, :]
        G_new = np.clip(G[members] + shift, 0.0, 1.0).astype(np.float32)
        kind = "drift"

    aff = sorted({refs[k][0] for k in members})
    sample = [aff[i] for i in rng.choice(len(aff), size=min(n_words_eval, len(aff)), replace=False)]
    scale = len(aff) / len(sample)
    ref_idx = rng.choice(len(words), size=min(n_ref, len(words)), replace=False)
    sample_words = [words[wi] for wi in sample]
    ref_words = [words[i] for i in ref_idx]
    n_ref_total = max(1, len(ref_words))
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)

    if all(hasattr(w, "vector") and hasattr(w.vector, "data") for w in sample_words + ref_words):
        S_v = np.stack([w.vector.data for w in sample_words], axis=0)
        R_v = np.stack([w.vector.data for w in ref_words], axis=0)
        d_sem = np.sqrt(np.sum((S_v[:, None, :] - R_v[None, :, :]) ** 2, axis=-1))
    else:
        d_sem = np.ones((len(sample_words), len(ref_words)), dtype=np.float32)

    s_ij = 1.0 - np.exp(-((d_sem / 0.35) ** 2))
    ref_freqs = np.array([float(getattr(o, "usage_frequency", 1.0)) for o in ref_words], dtype=np.float32)
    sample_freqs = np.array([float(getattr(w, "usage_frequency", 1.0)) for w in sample_words], dtype=np.float32)
    pair_weights = np.where(s_ij < 1e-3, 0.0, s_ij) * ref_freqs[None, :]
    for a_i, wa in enumerate(sample_words):
        for b_j, wb in enumerate(ref_words):
            if wa is wb:
                pair_weights[a_i, b_j] = 0.0

    s_by_len: dict[int, list[int]] = {}
    for a_i, wa in enumerate(sample_words):
        if wa.phonemes:
            s_by_len.setdefault(len(wa.phonemes), []).append(a_i)
    r_by_len: dict[int, list[int]] = {}
    for b_j, wb in enumerate(ref_words):
        if wb.phonemes:
            r_by_len.setdefault(len(wb.phonemes), []).append(b_j)

    def local_energy() -> tuple[float, float]:
        e_tok = sum(
            float(sample_freqs[a_i]) * word_energy(w_, profile=profile, env=env_fn(w_))
            for a_i, w_ in enumerate(sample_words)
        )
        r_tensors = {
            L2: np.stack([np.stack([p.g for p in ref_words[j].phonemes], axis=0) for j in r_idx], axis=0)
            for L2, r_idx in r_by_len.items()
        }
        conf_per_s = np.zeros(len(sample_words), dtype=np.float64)
        for L1, s_idx in s_by_len.items():
            A1 = np.stack([np.stack([p.g for p in sample_words[i].phonemes], axis=0) for i in s_idx], axis=0)
            for L2, r_idx in r_by_len.items():
                A2 = r_tensors[L2]
                if L1 == L2:
                    S1, S2 = A1[:, None, :, :], A2[None, :, :, :]
                else:
                    max_L = max(L1, L2)
                    i1 = np.linspace(0, L1 - 1, max_L).astype(np.int32)
                    i2 = np.linspace(0, L2 - 1, max_L).astype(np.int32)
                    S1, S2 = A1[:, i1, :][:, None, :, :], A2[:, i2, :][None, :, :, :]
                D = np.mean(sensory_distance(S1, S2), axis=-1)
                s_comp = getattr(profile, "syllable_complexity", 0.50) if profile else 0.50
                s_idx_p = getattr(profile, "synthesis_index", 0.50) if profile else 0.50
                is_tonal = ((1.0 / (1.0 + math.exp(6.0 * (s_comp - 0.40)))) * 0.6 + (1.0 / (1.0 + math.exp(6.0 * (s_idx_p - 0.40)))) * 0.4) >= 0.55
                if is_tonal:
                    D = D + 1.40 * np.mean(np.abs(S1[..., 7] - S2[..., 7]), axis=-1)
                conf_per_s[s_idx] += np.sum(pair_weights[np.ix_(s_idx, r_idx)] * np.exp(-(D * D) * inv_2sig2), axis=1)
        e_conf = float(lam_conf * eff_conf_scale * np.sum(sample_freqs * (conf_per_s / n_ref_total)))
        return e_tok, e_conf

    tok0, conf0 = local_energy()

    undo = []
    for row, k in enumerate(members):
        wi, pi = refs[k]
        old = words[wi].phonemes[pi]
        undo.append((wi, pi, old))
        words[wi].phonemes[pi] = Phoneme(G_new[row], duration=old.duration)
    for wi in aff:
        words[wi].phonemes = words[wi].phonemes

    tok1, conf1 = local_energy()
    dE = scale * ((tok1 - tok0) + (conf1 - conf0))
    accept = dE <= 0.0 or rng.random() < math.exp(-dE / max(T, 1e-6))

    if not accept:
        for wi, pi, old in undo:
            words[wi].phonemes[pi] = old
        for wi in aff:
            words[wi].phonemes = words[wi].phonemes

    return {
        "accepted": bool(accept), "kind": kind, "symbol": _ATTRACTOR_SYMBOLS[s],
        "target": target, "n_tokens": int(len(members)), "n_words": len(aff),
        "dE": float(dE), "d_token": float(scale * (tok1 - tok0)), "d_conf": float(scale * (conf1 - conf0)),
        "mutated_ids": {words[wi].id for wi in aff} if accept else set(),
    }