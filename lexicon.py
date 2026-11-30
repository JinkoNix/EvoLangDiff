"""
lexicon.py — Gesture Sampling, Root Coinage, and Derivational Morphology
with Frozen Parent Etymology Snapshots.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence
import numpy as np
import math

from acoustics import AcousticEngine
from language import inventory_counts
from phonetics import (
    render_word_trajectory,
    segment_effort,
    sensory_distance,
    _ATTRACTOR_MATRIX,
    _ATTRACTOR_SYMBOLS,
    _C_IDX,
    _V_IDX,
)
from semantics import DerivationRecord, DerivationType, ParentSnapshot, SemanticSpace, SemanticVector
from word import ClineStage, LexicalCategory, Morpheme, Phoneme, PhoneticHistoryEntry, Word, repair_phonemes

_ATTRACTOR_CLARITY: np.ndarray | None = None


def _attractor_clarities() -> np.ndarray:
    global _ATTRACTOR_CLARITY
    if _ATTRACTOR_CLARITY is None:
        ones = np.ones((len(_ATTRACTOR_MATRIX), 1), dtype=np.float32)
        vecs = np.hstack([_ATTRACTOR_MATRIX, ones])
        _ATTRACTOR_CLARITY = np.array(
            [AcousticEngine.get_auditory_features([v]).clarity_score for v in vecs],
            dtype=np.float64,
        )
    return _ATTRACTOR_CLARITY


def _np_rng(rng) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if hasattr(rng, "integers"):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if hasattr(rng, "getrandbits"):
        return np.random.default_rng(rng.getrandbits(32))
    return np.random.default_rng()


def sample_segment(
    vowel: bool,
    counts: np.ndarray | None = None,
    env=None,
    rng=None,
    T: float = 0.09,
    alpha: float = 1.0,
) -> int:
    rng = _np_rng(rng)
    idx = _V_IDX if vowel else _C_IDX
    c = (
        np.asarray(counts, dtype=np.float64)[idx]
        if (counts is not None and len(counts) >= len(_ATTRACTOR_SYMBOLS))
        else np.zeros(len(idx), dtype=np.float64)
    )
    c_sum = float(c.sum())
    cand_mat = _ATTRACTOR_MATRIX[idx]
    efforts = segment_effort(cand_mat, env=env)
    clarities = np.array([
        AcousticEngine.get_auditory_features([np.append(g, 1.0)], env=env).clarity_score
        for g in cand_mat
    ], dtype=np.float64)

    if c_sum > 0.0 and rng.random() >= (alpha / (c_sum + alpha)):
        score = efforts - 0.35 * clarities
        w = c * np.exp(-(score - score.min()) / 0.35)
        w /= w.sum()
        return int(idx[int(rng.choice(len(idx), p=w))])

    active = c > 0.0
    repulsion = np.zeros(len(idx), dtype=np.float64)
    if np.any(active):
        cand_afs = [AcousticEngine.get_auditory_features([np.append(g, 1.0)], env=env) for g in cand_mat]
        act_afs = [AcousticEngine.get_auditory_features([np.append(g, 1.0)], env=env) for g in cand_mat[active]]
        repulsion = np.array([
            sum(math.exp(-((AcousticEngine.auditory_distance(ca, aa) / 1.05) ** 2)) for aa in act_afs)
            for ca in cand_afs
        ], dtype=np.float64)

    cost = efforts - 0.38 * clarities + 0.55 * repulsion
    w = np.exp(-(cost - cost.min()) / T)
    w /= w.sum()
    return int(idx[int(rng.choice(len(idx), p=w))])


def extract_active_inventory_idx(phonemes_list: Sequence[Sequence[Phoneme]]) -> tuple[np.ndarray, np.ndarray]:
    dummy = [SimpleNamespace(phonemes=ph, usage_frequency=1.0) for ph in phonemes_list if ph]
    if not dummy:
        return _V_IDX, _C_IDX
    counts = inventory_counts(dummy)
    act_v = _V_IDX[counts[_V_IDX] > 0]
    act_c = _C_IDX[counts[_C_IDX] > 0]
    return (act_v if len(act_v) >= 2 else _V_IDX), (act_c if len(act_c) >= 4 else _C_IDX)


def adapt_phonemes_to_inventory(
    donor_ph: Sequence[Phoneme],
    act_v: np.ndarray,
    act_c: np.ndarray,
    profile=None,
    rng=None,
    fidelity_mean: float = 0.86,
    fidelity_std: float = 0.08,
) -> list[Phoneme]:
    rng = _np_rng(rng)
    adapted: list[Phoneme] = []
    for p in donor_ph:
        pool = act_v if p.is_vowel else act_c
        d = sensory_distance(_ATTRACTOR_MATRIX[pool], p.g[None, :])
        order = np.argsort(d)[:min(2, len(d))]
        d_sel = d[order]
        probs = np.exp(-(d_sel - d_sel.min()) / 0.12)
        probs /= probs.sum()
        best_g = _ATTRACTOR_MATRIX[int(pool[order[int(rng.choice(len(order), p=probs))]])]
        alpha = float(np.clip(rng.normal(fidelity_mean, fidelity_std), 0.55, 1.0))
        adapted.append(Phoneme(alpha * best_g + (1.0 - alpha) * p.g, duration=p.duration))
    return repair_phonemes(adapted, profile=profile, max_passes=2)


class LexiconGenerator:
    TOKEN_JITTER = 0.006

    @classmethod
    def _realize(cls, symbol_index: int, rng: np.random.Generator, vowel: bool) -> Phoneme:
        g = _ATTRACTOR_MATRIX[symbol_index].astype(np.float32).copy()
        g = np.clip(g + rng.normal(0.0, cls.TOKEN_JITTER, size=9).astype(np.float32), 0.0, 1.0)
        sym = _ATTRACTOR_SYMBOLS[symbol_index]
        if vowel:
            tau = 1.35 if rng.random() < 0.20 else 1.00
        elif sym in {"ʘ", "ǀ", "ǃ", "ǂ", "ǁ"}:
            tau = 0.85
        else:
            tau = 1.00
        return Phoneme(g, duration=tau)

    @classmethod
    def synthesize_constriction_gesture(cls, env=None, counts: np.ndarray | None = None, rng=None) -> Phoneme:
        rng = _np_rng(rng)
        return cls._realize(sample_segment(False, counts=counts, env=env, rng=rng), rng, vowel=False)

    @classmethod
    def synthesize_resonant_gesture(cls, env=None, counts: np.ndarray | None = None, rng=None) -> Phoneme:
        rng = _np_rng(rng)
        return cls._realize(sample_segment(True, counts=counts, env=env, rng=rng), rng, vowel=True)

    @classmethod
    def generate_gestural_root(
        cls,
        profile=None,
        env=None,
        existing_words: Sequence[Word] | None = None,
        rng=None,
        existing_counts: np.ndarray | None = None,
        existing_forms: set[str] | None = None,
    ) -> list[Phoneme]:
        from phonetics import readout_batch, trajectory_distance, word_energy

        rng = _np_rng(rng)
        s_comp = getattr(profile, "syllable_complexity", 0.50) if profile else 0.50

        counts = existing_counts if (existing_counts is not None and float(existing_counts.sum()) > 0.0) else None
        if counts is None and existing_words:
            c = inventory_counts(existing_words)
            counts = c if float(c.sum()) > 0.0 else None

        active_set = set(np.flatnonzero(counts > 0).tolist()) if counts is not None else set()
        forms_set = existing_forms if existing_forms is not None else (
            {w.plain_form for w in existing_words} if existing_words else set()
        )

        ref_pool = list(existing_words[-48:]) if existing_words else []
        ref_data = []
        for w in ref_pool:
            if not w.phonemes:
                continue
            t_w = w.tensor if hasattr(w, "tensor") else np.stack([p.vector for p in w.phonemes], axis=0)
            ref_data.append((t_w[:, :9], AcousticEngine.get_auditory_features(t_w, env=env)))
        lex_scale = 1.0 + 0.35 * math.log1p(len(existing_words) / 30.0) if existing_words else 1.0

        candidates: list[list[Phoneme]] = []
        for _ in range(18):
            draw_v = lambda: cls._realize(sample_segment(True, counts=counts, env=env, rng=rng, T=0.08, alpha=1.4), rng, vowel=True)
            draw_c = lambda: cls._realize(sample_segment(False, counts=counts, env=env, rng=rng, T=0.08, alpha=1.4), rng, vowel=False)

            roll = rng.random()
            if roll < 0.14:
                v1 = draw_v()
                raw = [v1] if (len(ref_data) < 4 and rng.random() < 0.50) else [v1, v1.drift()]
            elif roll < 0.46:
                raw = [draw_c(), draw_v()]
            elif roll < (0.46 + 0.20 * s_comp):
                raw = [draw_c(), draw_c(), draw_v()]
            elif roll < (0.68 + 0.15 * s_comp):
                raw = [draw_c(), draw_v(), draw_c()]
            else:
                c1, v1 = draw_c(), draw_v()
                if rng.random() < 0.50:
                    raw = [c1, v1, c1.drift(), v1.drift()]
                else:
                    raw = [c1, v1, draw_c(), draw_v()]

            repaired = repair_phonemes(raw, profile=profile)
            if repaired and any(p.is_vowel for p in repaired):
                candidates.append(repaired)

        if not candidates:
            return [cls.synthesize_constriction_gesture(env, counts, rng), cls.synthesize_resonant_gesture(env, counts, rng)]

        scored: list[tuple[float, list[Phoneme]]] = []
        for cand in candidates:
            cand_tensor = np.stack([p.vector for p in cand], axis=0)
            e_cost = word_energy(cand_tensor, profile=profile, env=env)
            cand_af = AcousticEngine.get_auditory_features(cand_tensor, env=env)

            novel_count = sum(1 for sym_i in readout_batch(cand_tensor[:, :9]) if int(sym_i) not in active_set) if active_set else 0
            inv_pen = 1.15 * novel_count

            conf_pen = 0.0
            for ref_g, ref_af in ref_data:
                d_aud = AcousticEngine.auditory_distance(cand_af, ref_af)
                d_traj = trajectory_distance(cand_tensor[:, :9], ref_g)
                conf_pen += 5.0 * math.exp(-((min(d_aud, d_traj * 1.3) / 1.15) ** 2))
                if d_aud < 1.15:
                    conf_pen += 25.0 * (1.15 - d_aud)
                if d_traj < 0.70:
                    conf_pen += 20.0 * (0.70 - d_traj)
            conf_pen *= lex_scale

            plain = render_word_trajectory(cand_tensor)[1]
            dup_pen = 30.0 if plain in forms_set else 0.0
            scored.append((e_cost + inv_pen + conf_pen + dup_pen, cand))

        scored.sort(key=lambda item: item[0])
        top_k = scored[:min(3, len(scored))]
        vals = np.array([s for s, _ in top_k], dtype=np.float64)
        probs = np.exp(-(vals - vals.min()) / 0.18)
        probs /= probs.sum()
        return top_k[int(rng.choice(len(top_k), p=probs))][1]

    @classmethod
    def derive_productive_concept(
        cls,
        base_word: Word,
        derivation_kind: str,
        lang_lexicon: Sequence[Word],
        profile=None,
        env=None,
        epoch: int = 0,
    ) -> Word | None:
        from translator import SemanticTranslator
        anchor_map = {
            "agent": SemanticSpace.PERSON,
            "instrument": SemanticSpace.STONE,
            "locative": SemanticSpace.EARTH,
            "diminutive": SemanticSpace.MINI,
            "augmentative": SemanticSpace.HUGE,
        }
        target_anchor = anchor_map.get(derivation_kind, SemanticSpace.PERSON)

        cand_modifiers = [
            w for w in lang_lexicon
            if w.id != base_word.id and w.id not in base_word.derivation.local_parent_ids
        ]
        if not cand_modifiers:
            return None
        mod_word = min(cand_modifiers, key=lambda w: w.vector.distance_to(target_anchor))

        if derivation_kind == "agent":
            new_data = base_word.vector.data * 0.55 + mod_word.vector.data * 0.45
            new_data[0] = max(new_data[0], 0.58)
            new_data[1] = max(new_data[1], 0.85)
        elif derivation_kind == "instrument":
            new_data = base_word.vector.data * 0.50 + mod_word.vector.data * 0.50
            new_data[0] = max(new_data[0], 0.80)
            new_data[1] = min(new_data[1], 0.20)
        elif derivation_kind == "locative":
            new_data = base_word.vector.data * 0.40 + mod_word.vector.data * 0.60
            new_data[0] = max(new_data[0], 0.62)
            new_data[6] = max(new_data[6], 0.70)
        elif derivation_kind == "diminutive":
            new_data = base_word.vector.data.copy()
            new_data[0] = max(new_data[0], 0.55)
            new_data[3] = max(0.05, new_data[3] - 0.35)
            new_data[6] = max(0.05, new_data[6] - 0.40)
        else:
            new_data = base_word.vector.data.copy()
            new_data[0] = max(new_data[0], 0.55)
            new_data[3] = min(0.95, new_data[3] + 0.35)
            new_data[6] = min(0.95, new_data[6] + 0.35)

        new_vec = SemanticVector.from_array(new_data)

        first_v = next((idx for idx, p in enumerate(mod_word.phonemes) if p.is_vowel), None)
        affix_p = mod_word.phonemes[: first_v + 1] if first_v is not None else mod_word.phonemes[:1]
        stem_p = base_word.phonemes[:4] if len(base_word.phonemes) > 4 else base_word.phonemes

        h = getattr(profile, "head_directionality", 0.50)
        raw_p = (stem_p + affix_p) if h >= 0.50 else (affix_p + stem_p)
        repaired_p = repair_phonemes(raw_p, profile=profile)
        if not repaired_p or not any(p.is_vowel for p in repaired_p):
            return None

        base_af = AcousticEngine.get_auditory_features(base_word.tensor)
        new_tensor = np.stack([p.vector for p in repaired_p], axis=0)
        new_af = AcousticEngine.get_auditory_features(new_tensor)
        if AcousticEngine.auditory_distance(new_af, base_af) < 0.65 or new_af.clarity_score < base_af.clarity_score * 0.94:
            return None

        m_base = Morpheme(stem_p, root_family_id=base_word.derivation.root_family_id)
        m_aff = Morpheme(affix_p, root_family_id=mod_word.derivation.root_family_id, is_grammatical=True, stage=ClineStage.BOUND_AFFIX)
        b_gloss = SemanticTranslator.translate_vector_compositional(base_word.vector)
        m_gloss = SemanticTranslator.translate_vector_compositional(mod_word.vector)
        origin_ev = f"Derived ({derivation_kind}) from /{base_word.plain_form}/ «{b_gloss}» + /{''.join(p.ipa for p in affix_p)}/"

        snapshots = (
            ParentSnapshot(base_word.id, base_word.form, b_gloss, base_word.tensor.copy()),
            ParentSnapshot(mod_word.id, mod_word.form, m_gloss, mod_word.tensor.copy()),
        )

        return Word(
            vector=new_vec,
            phonemes=repaired_p,
            morphemes=[m_base, m_aff] if h >= 0.50 else [m_aff, m_base],
            derivation=DerivationRecord(
                root_family_id=base_word.derivation.root_family_id,
                derivation_type=DerivationType.AFFIXATION,
                local_parent_ids=(base_word.id, mod_word.id),
                parent_snapshots=snapshots,
            ),
            category=LexicalCategory.CONTENT_OPEN,
            usage_frequency=1.2,
            generation_born=epoch,
            history=[PhoneticHistoryEntry(epoch=epoch, tensor=new_tensor.copy(), event=origin_ev)],
        )

    @classmethod
    def compound_concepts(
        cls,
        w1: Word,
        w2: Word,
        profile=None,
        epoch: int = 0,
    ) -> Word | None:
        from translator import SemanticTranslator
        if w1.id == w2.id or w2.id in w1.derivation.local_parent_ids or w1.id in w2.derivation.local_parent_ids:
            return None
        if w1.vector.distance_to(w2.vector) < 0.35:
            return None

        h = getattr(profile, "head_directionality", 0.50)
        p1 = w1.phonemes[:3] if len(w1.phonemes) > 3 else w1.phonemes
        p2 = w2.phonemes[:3] if len(w2.phonemes) > 3 else w2.phonemes
        raw_p = (p1 + p2) if h >= 0.50 else (p2 + p1)
        repaired_p = repair_phonemes(raw_p, profile=profile)
        if not repaired_p or not any(p.is_vowel for p in repaired_p):
            return None

        new_vec = w1.vector.blend(w2.vector, weight=0.55)
        if new_vec.concreteness < 0.52 and (w1.vector.concreteness >= 0.45 or w2.vector.concreteness >= 0.45):
            arr = new_vec.data.copy()
            arr[0] = 0.55
            new_vec = SemanticVector.from_array(arr)

        new_tensor = np.stack([p.vector for p in repaired_p], axis=0)
        new_af = AcousticEngine.get_auditory_features(new_tensor)
        b1_af = AcousticEngine.get_auditory_features(w1.tensor)
        b2_af = AcousticEngine.get_auditory_features(w2.tensor)

        if AcousticEngine.auditory_distance(new_af, b1_af) < 0.65 or AcousticEngine.auditory_distance(new_af, b2_af) < 0.65:
            return None
        if new_af.clarity_score < min(b1_af.clarity_score, b2_af.clarity_score) * 0.92:
            return None

        m1 = Morpheme(p1, root_family_id=w1.derivation.root_family_id)
        m2 = Morpheme(p2, root_family_id=w2.derivation.root_family_id)
        g1 = SemanticTranslator.translate_vector_compositional(w1.vector)
        g2 = SemanticTranslator.translate_vector_compositional(w2.vector)
        origin_ev = f"Compounded from /{w1.plain_form}/ «{g1}» + /{w2.plain_form}/ «{g2}»"

        snapshots = (
            ParentSnapshot(w1.id, w1.form, g1, w1.tensor.copy()),
            ParentSnapshot(w2.id, w2.form, g2, w2.tensor.copy()),
        )

        return Word(
            vector=new_vec,
            phonemes=repaired_p,
            morphemes=[m1, m2] if h >= 0.50 else [m2, m1],
            derivation=DerivationRecord(
                root_family_id=w1.derivation.root_family_id,
                derivation_type=DerivationType.COMPOUND,
                local_parent_ids=(w1.id, w2.id),
                parent_snapshots=snapshots,
            ),
            category=LexicalCategory.CONTENT_OPEN,
            usage_frequency=1.1,
            generation_born=epoch,
            history=[PhoneticHistoryEntry(epoch=epoch, tensor=new_tensor.copy(), event=origin_ev)],
        )

    @classmethod
    def populate_proto_lexicon(cls, population: float = 0.50, rng=None, env=None, **kwargs) -> list[Word]:
        rng = _np_rng(rng if rng is not None else kwargs.get("seed"))
        words: list[Word] = []
        env = env or SimpleNamespace(population=population)

        seeds = list(SemanticSpace.BIOLOGICAL_COGNITIVE_SEEDS)
        order = rng.permutation(len(seeds))

        for idx in order:
            seed_vec = seeds[int(idx)]
            phonemes = cls.generate_gestural_root(profile=None, env=env, existing_words=words, rng=rng)
            valence_intensity = abs(seed_vec.valence - 0.50) + seed_vec.potency * 0.40
            scaled_phonemes = [
                Phoneme(p.g, duration=round(p.duration * (0.85 + 0.30 * valence_intensity), 2))
                for p in phonemes
            ]
            cat = LexicalCategory.FUNCTIONAL_CLOSED if seed_vec.is_grammatical else LexicalCategory.CONTENT_OPEN

            words.append(
                Word(
                    vector=seed_vec,
                    phonemes=scaled_phonemes,
                    derivation=DerivationRecord(root_family_id=len(words) + 1),
                    usage_frequency=1.5,
                    category=cat,
                    generation_born=0,
                )
            )

        return words

    @classmethod
    def coin_site_word(
        cls,
        rng,
        epoch: int,
        elev: float,
        disch: float,
        env_site,
        prof_site,
        active_local: Sequence[Word],
        act_vecs: np.ndarray,
        local_pool: Sequence,
        clash_pool: Sequence[Word],
        ext_counts,
        ext_forms,
        dom_pol_name: str,
        max_fam: int,
    ) -> tuple[Word | None, int]:
        from phonetics import trajectory_distance
        from translator import SemanticTranslator, _MAT_NOUN, _MAT_VERB, _MAT_ADJ

        rng = _np_rng(rng)
        content_cands = [
            w for w in active_local
            if w.category == LexicalCategory.CONTENT_OPEN and len(w.phonemes) <= 5
            and w.vector.concreteness >= 0.48 and SemanticTranslator.get_pos(w.vector) != "Particle"
        ]
        new_word = None
        coin_roll = rng.random()

        if coin_roll < 0.28 and len(content_cands) >= 2:
            base_cand = content_cands[int(rng.integers(len(content_cands)))]
            deriv_mode = str(rng.choice(["agent", "instrument", "locative", "diminutive", "augmentative"]))
            new_word = cls.derive_productive_concept(
                base_cand, deriv_mode, active_local, profile=prof_site, env=env_site, epoch=epoch
            )
        elif coin_roll < 0.53 and len(content_cands) >= 2:
            c1, c2 = rng.choice(len(content_cands), size=2, replace=False)
            new_word = cls.compound_concepts(content_cands[int(c1)], content_cands[int(c2)], profile=prof_site, epoch=epoch)
        elif coin_roll < 0.75 and len(active_local) >= 1:
            if elev < 0.08:
                base_pt = np.array([0.85, 0.45, 0.65, 0.55, 0.75, 0.25, 0.85], dtype=np.float32)
            elif elev > 0.45:
                base_pt = np.array([0.92, 0.15, 0.45, 0.82, 0.20, 0.15, 0.78], dtype=np.float32)
            elif disch > 1.2:
                base_pt = np.array([0.88, 0.48, 0.72, 0.52, 0.80, 0.30, 0.78], dtype=np.float32)
            else:
                base_pt = np.array([0.65, 0.55, 0.55, 0.50, 0.50, 0.55, 0.45], dtype=np.float32)
            target_vec = SemanticVector(*np.clip(base_pt + rng.normal(0.0, 0.20, size=7), 0.05, 0.95))
            if len(act_vecs) == 0 or float(np.min(np.linalg.norm(act_vecs - target_vec.data, axis=1))) >= 0.18:
                new_ph = cls.generate_gestural_root(profile=prof_site, env=env_site, existing_words=local_pool, rng=rng, existing_counts=ext_counts, existing_forms=ext_forms)
                if new_ph and any(p.is_vowel for p in new_ph):
                    max_fam += 1
                    new_word = Word(
                        vector=target_vec, phonemes=new_ph, derivation=DerivationRecord(root_family_id=max_fam),
                        category=LexicalCategory.CONTENT_OPEN, generation_born=epoch,
                        history=[PhoneticHistoryEntry(epoch=epoch, tensor=np.stack([p.vector for p in new_ph], axis=0), event=f"Biome Root Coined ({dom_pol_name})")],
                    )
        else:
            proto_pool = np.vstack([_MAT_NOUN, _MAT_VERB, _MAT_ADJ])
            if len(act_vecs) > 0:
                d_nearest = np.min(np.linalg.norm(proto_pool[:, None, :] - act_vecs[None, :, :], axis=-1), axis=1)
                w_p = np.exp((d_nearest - d_nearest.max()) / 0.15)
                w_p /= w_p.sum()
                base_proto = proto_pool[int(rng.choice(len(proto_pool), p=w_p))]
            else:
                base_proto = proto_pool[int(rng.integers(len(proto_pool)))]
            target_vec = SemanticVector(*np.clip(base_proto + rng.normal(0.0, 0.08, size=7), 0.05, 0.95))
            if len(act_vecs) == 0 or float(np.min(np.linalg.norm(act_vecs - target_vec.data, axis=1))) >= 0.18:
                new_ph = cls.generate_gestural_root(profile=prof_site, env=env_site, existing_words=local_pool, rng=rng, existing_counts=ext_counts, existing_forms=ext_forms)
                if new_ph and any(p.is_vowel for p in new_ph):
                    max_fam += 1
                    new_word = Word(
                        vector=target_vec, phonemes=new_ph, derivation=DerivationRecord(root_family_id=max_fam),
                        category=LexicalCategory.CONTENT_OPEN, generation_born=epoch,
                        history=[PhoneticHistoryEntry(epoch=epoch, tensor=np.stack([p.vector for p in new_ph], axis=0), event=f"Niche Root Coined ({dom_pol_name})")],
                    )

        if new_word is None:
            return None, max_fam

        cand_tensor, cand_plain, cand_parents = new_word.tensor[:, :9], new_word.plain_form, new_word.derivation.local_parent_ids
        sem_floor = 0.08 if new_word.derivation.derivation_type in (DerivationType.COMPOUND, DerivationType.AFFIXATION) else 0.16
        if len(act_vecs) > 0 and float(np.min(np.linalg.norm(act_vecs - new_word.vector.data, axis=1))) < sem_floor:
            return None, max_fam
        if any((cand_parents and e.derivation.local_parent_ids == cand_parents) or (len(e.phonemes) > 0 and (e.plain_form == cand_plain or trajectory_distance(cand_tensor, e.tensor[:, :9]) < 0.35)) for e in clash_pool):
            return None, max_fam

        return new_word, max_fam


class VirtualLexiconEngine:
    """
    Expands core spatialized roots into a large, rule-driven Virtual Lexicon
    using the dialect's living affixes, head-directionality, and phonology.
    """

    SCHEMAS = (
        ("agent",        SemanticSpace.PERSON, 0, "Noun",      "{base}-er"),
        ("locative",     SemanticSpace.EARTH,  6, "Noun",      "{base}-place"),
        ("instrument",   SemanticSpace.STONE,  0, "Noun",      "{base}-tool"),
        ("quality",      SemanticSpace.GOOD,   2, "Noun",      "{base}-ness"),
        ("adjectival",   SemanticSpace.THIS,   3, "Adjective", "{base}-like"),
        ("privative",    SemanticSpace.NOT,    2, "Adjective", "un-{base}"),
        ("causative",    SemanticSpace.MAKE,   4, "Verb",      "make-{base}"),
        ("diminutive",   SemanticSpace.MINI,   6, "Noun",      "little {base}"),
    )

    @classmethod
    def estimate_total_vocabulary(cls, core_words: Sequence[Word], lang, paradigm) -> int:
        n_roots = max(1, len(core_words))
        s_idx = getattr(lang.profile, "synthesis_index", 0.50)
        pop = getattr(lang, "population", 0.50)
        infra = getattr(lang, "infrastructure", 0.0)
        n_cls = len(getattr(paradigm, "noun_classes", []))
        deriv_mult = 2.5 + 4.5 * s_idx + 1.8 * math.log1p(pop) + 0.6 * n_cls
        comp_potential = min(140000, int(0.18 * (n_roots ** 1.75) * (0.45 + 0.55 * math.tanh(infra * 0.25))))
        return int(n_roots * deriv_mult + comp_potential)

    @classmethod
    def generate_virtual_sample(
        cls,
        core_words: Sequence[Word],
        lang,
        paradigm,
        max_entries: int = 90,
        epoch: int = 0,
        ancestor_map: dict[int, Word] | None = None,
    ) -> list[tuple[Word, str]]:
        from translator import SemanticTranslator
        roots = [w for w in core_words if w.id > 0 and w.category == LexicalCategory.CONTENT_OPEN and 1 <= len(w.phonemes) <= 5]
        if len(roots) < 4:
            return []

        h = getattr(lang.profile, "head_directionality", 0.50)
        affix_map: dict[str, tuple[Word, list[Phoneme]]] = {}
        all_pool = [w for w in core_words if w.id > 0 and w.phonemes]
        for kind, anchor, _, _, _ in cls.SCHEMAS:
            mod_w = min(all_pool, key=lambda w: w.vector.distance_to(anchor))
            first_v = next((i for i, p in enumerate(mod_w.phonemes) if p.is_vowel), None)
            aff_p = mod_w.phonemes[: first_v + 1] if first_v is not None else mod_w.phonemes[:1]
            aff_p = [Phoneme(p.g, duration=max(0.55, p.duration * 0.80)) for p in aff_p]
            affix_map[kind] = (mod_w, aff_p)

        out: list[tuple[Word, str]] = []
        seen_ids: set[int] = set()
        step_stride = max(1, len(roots) // max(1, max_entries // 3))
        sampled_roots = roots[::step_stride][:35]

        for r_idx, base_w in enumerate(sampled_roots):
            base_pos = SemanticTranslator.get_pos(base_w.vector)
            base_gloss = SemanticTranslator.translate_vector_compositional(base_w.vector, target_pos=base_pos)
            anc = ancestor_map.get(base_w.id) if ancestor_map else None

            for s_offset in range(3):
                schema_idx = (r_idx + s_offset * 3) % len(cls.SCHEMAS)
                kind, _, _, target_pos, gloss_tpl = cls.SCHEMAS[schema_idx]
                if kind in ("privative", "quality") and base_pos not in ("Adjective", "Verb", "Noun"):
                    continue
                if kind == "adjectival" and base_pos != "Noun":
                    continue
                if kind == "causative" and base_pos not in ("Verb", "Adjective"):
                    continue

                mod_w, aff_p = affix_map[kind]
                if mod_w.id == base_w.id:
                    continue

                is_pref = (kind in ("privative", "causative")) or (h < 0.45)
                stem_p = base_w.phonemes[:4]
                raw_p = (aff_p + stem_p) if is_pref else (stem_p + aff_p)
                repaired = repair_phonemes(raw_p, profile=lang.profile, max_passes=2)
                if not repaired or not any(p.is_vowel for p in repaired):
                    continue

                vid = -(abs(base_w.id) * 100 + schema_idx + 10)
                if vid in seen_ids:
                    continue
                seen_ids.add(vid)

                vec_data = base_w.vector.data.copy()
                if target_pos == "Noun":
                    vec_data[0] = max(vec_data[0], 0.65)
                elif target_pos == "Adjective":
                    vec_data[0] = 0.38
                    vec_data[2] = 1.0 - vec_data[2] if kind == "privative" else vec_data[2]
                    vec_data[3] = max(vec_data[3], 0.78) if kind == "adjectival" else vec_data[3]
                elif target_pos == "Verb":
                    vec_data[0] = min(vec_data[0], 0.48)
                    vec_data[4] = max(vec_data[4], 0.85)

                v_vec = SemanticVector.from_array(vec_data)
                v_gloss = gloss_tpl.format(base=base_gloss)

                v_hist: list[PhoneticHistoryEntry] = []
                if anc is not None and anc.form and anc.form != base_w.form:
                    v_hist.append(PhoneticHistoryEntry(
                        epoch=anc.generation_born,
                        tensor=anc.tensor.copy(),
                        event=f"Proto-Root /{anc.form}/ «{base_gloss}»",
                    ))
                    v_hist.append(PhoneticHistoryEntry(
                        epoch=epoch,
                        tensor=base_w.tensor.copy(),
                        event=f"Evolved Stem /{base_w.form}/",
                    ))
                else:
                    v_hist.append(PhoneticHistoryEntry(
                        epoch=base_w.generation_born,
                        tensor=base_w.tensor.copy(),
                        event=f"Base Root /{base_w.plain_form}/ «{base_gloss}»",
                    ))
                v_hist.append(PhoneticHistoryEntry(
                    epoch=epoch,
                    tensor=np.stack([p.vector for p in repaired], axis=0),
                    event=f"Productive {kind} (+/{''.join(p.ipa for p in aff_p)}/)",
                ))

                mod_gloss = SemanticTranslator.translate_vector_compositional(mod_w.vector)
                w_virt = Word(
                    word_id=vid, vector=v_vec, phonemes=repaired,
                    derivation=DerivationRecord(
                        root_family_id=base_w.derivation.root_family_id,
                        derivation_type=DerivationType.AFFIXATION,
                        local_parent_ids=(base_w.id, mod_w.id),
                        parent_snapshots=(
                            ParentSnapshot(base_w.id, base_w.form, base_gloss),
                            ParentSnapshot(mod_w.id, mod_w.form, mod_gloss),
                        ),
                    ),
                    category=LexicalCategory.CONTENT_OPEN,
                    usage_frequency=round(max(0.01, base_w.usage_frequency * 0.45), 2),
                    generation_born=epoch,
                    history=v_hist,
                )
                out.append((w_virt, v_gloss))
                if len(out) >= max_entries:
                    return out
        return out