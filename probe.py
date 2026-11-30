"""
probe.py — Float-Coordinate Dialect Realizer and Diachronic Lexicon Extractor.
"""

from __future__ import annotations

import math
import re
from collections import Counter, namedtuple
from typing import Sequence
import numpy as np

from grammar import GrammarEngine
from language import Language, LanguageProfile, inventory_size
from lexicon import VirtualLexiconEngine, adapt_phonemes_to_inventory, extract_active_inventory_idx
from phonetics import render_and_extract_tones, trajectory_distance, word_energy
from semantics import DerivationRecord, DerivationType, LoanProvenance, SemanticSpace
from translator import SemanticTranslator
from word import LexicalCategory, Phoneme, PhoneticHistoryEntry, Word, repair_phonemes
from world_grid import WorldGrid

EnvRecord = namedtuple("EnvRecord", ["altitude", "humidity", "temperature", "vegetation", "fauna", "roughness", "population"])


def _uninhabited(cell: dict, current_epoch: int, nearby_landmarks: list, name: str, message: str) -> dict:
    return {
        "is_water": False, "is_uninhabited": True, "coordinates": (cell["x"], cell["y"]),
        "dialect_name": name, "epoch": current_epoch,
        "geography": {
            "elevation": cell["elevation"], "temperature": cell["temperature"],
            "humidity": cell["humidity"], "vegetation": cell["vegetation"],
            "fauna": cell["fauna"], "terrain_permeability": cell["permeability"],
            "nearby_landmarks": nearby_landmarks,
        },
        "demographics": {
            "population": 0, "raw_pop": 0.0,
            "carrying_capacity": cell["carrying_capacity"],
            "infrastructure": cell["infrastructure"],
            "settlement_tier": cell["settlement_tier"],
            "net_calories": cell["net_calories"],
            "prestige": cell["prestige"],
        },
        "polity": {
            "dominant_id": -1, "name": "Unclaimed Territory",
            "literal_meaning": "No Sovereign", "control_percentage": 0.0,
            "is_capital": False, "color": [80, 80, 80],
        },
        "cultural_attention": cell["attention"], "message": message,
    }


class DialectProbe:
    @classmethod
    def evoke_pixel_dialect(
        cls,
        grid: WorldGrid,
        x: float,
        y: float,
        epoch: int | None = None,
        **kwargs,
    ) -> dict:
        current_epoch = epoch if epoch is not None else grid.epoch
        x_f = float(np.clip(x, 0.0, grid.W - 1.0))
        y_f = float(np.clip(y, 0.0, grid.H - 1.0))
        ix, iy = int(round(x_f)), int(round(y_f))

        cache_key = (round(x_f, 2), round(y_f, 2), current_epoch)
        if cache_key in grid._probe_cache:
            return grid._probe_cache[cache_key]

        cell = grid.get_cell_state(x_f, y_f)
        alt, pop = cell["elevation"], cell["population"]

        if alt <= 0.0:
            res = {
                "is_water": True, "is_uninhabited": True, "coordinates": (cell["x"], cell["y"]),
                "dialect_name": "Marine Expanse (Open Water)", "epoch": current_epoch,
                "geography": {
                    "elevation": cell["elevation"], "depth_meters": int(round(abs(alt) * 3800)),
                    "temperature": cell["temperature"], "humidity": cell["humidity"],
                    "vegetation": 0.0, "fauna": 0.0, "terrain_permeability": cell["permeability"], "nearby_landmarks": [],
                },
                "demographics": {
                    "population": 0, "carrying_capacity": 0.0, "infrastructure": 0.0,
                    "settlement_tier": "Open Ocean", "net_calories": 0.0, "prestige": 0.0,
                },
                "cultural_attention": cell["attention"], "message": "Open ocean waters.",
            }
            grid._probe_cache[cache_key] = res
            return res

        nearby_landmarks = [
            {
                "name": lm.name_endonym or f"Site_{lm.id}",
                "gloss": lm.gloss or "Landmark",
                "feature_type": lm.feature_type,
                "distance_km": round(d * 25.0, 1),
                "substrate_name": lm.substrate_name,
                "etymology": lm.etymology_log[-1] if lm.etymology_log else "",
            }
            for lm in grid.landmarks.values()
            if (d := math.hypot(lm.x - x_f, lm.y - y_f)) <= 10.0
        ]
        nearby_landmarks.sort(key=lambda item: item["distance_km"])
        nearby_landmarks = nearby_landmarks[:12]

        if pop < 0.008:
            res = _uninhabited(cell, current_epoch, nearby_landmarks, "Pristine Wilderness (Uninhabited)", "Unsettled wilderness.")
            grid._probe_cache[cache_key] = res
            return res

        h, s_idx, s_comp = cell["head_directionality"], cell["synthesis_index"], cell["syllable_complexity"]
        profile = LanguageProfile(
            name=f"Dialect_({x_f:.2f},{y_f:.2f})",
            head_directionality=h,
            synthesis_index=s_idx,
            syllable_complexity=s_comp,
            max_transition_cost=1.80 + 3.60 * s_comp,
        )
        dialect_lang = Language(name=profile.name, profile=profile, population=pop)
        dialect_lang.cultural_attention = list(np.asarray(cell["attention"], dtype=np.float32))
        dialect_lang.infrastructure = float(cell["infrastructure"])

        rough_field = getattr(grid, "roughness", None)
        env = EnvRecord(
            altitude=alt, humidity=cell["humidity"], temperature=cell["temperature"],
            vegetation=cell["vegetation"], fauna=cell["fauna"],
            roughness=float(grid._bilerp(rough_field, x_f, y_f)) if rough_field is not None else 0.10,
            population=pop,
        )
        has_tone = ((1.0 / (1.0 + math.exp(6.0 * (s_comp - 0.40)))) * 0.6 + (1.0 / (1.0 + math.exp(6.0 * (s_idx - 0.40)))) * 0.4) >= 0.55
        dialect_lang.is_tonal = has_tone

        n_manifold = len(grid.lexical_manifold)
        if hasattr(grid, "get_presence_column_interp"):
            pres = grid.get_presence_column_interp(x_f, y_f)
        elif hasattr(grid, "get_presence_column"):
            pres = grid.get_presence_column(ix, iy)
        else:
            pres = grid.word_presence[:n_manifold, iy, ix]

        order = np.argsort(-pres)
        active_indices = order[pres[order] > 0.003]
        if len(active_indices) < 20:
            active_indices = order[:min(n_manifold, max(24, int(n_manifold * 0.4)))]
        active_indices = [int(i) for i in active_indices]

        phi = np.zeros(9, dtype=np.float32)
        if hasattr(grid, "phonetic_bias"):
            phi += grid._bilerp(grid.phonetic_bias, x_f, y_f)
        if hasattr(grid, "phonetic_drift_field"):
            phi += grid._bilerp(grid.phonetic_drift_field, x_f, y_f)
        phi_v = phi.copy()
        phi_v[7], phi_v[8] = 0.0, 0.0
        phi_c = phi.copy()
        phi_c[4] *= 0.25

        dom_polity_id = cell["polity"]["dominant_id"]
        pol_by_id = {p.id: p for p in grid.polities}
        dom_polity = pol_by_id.get(dom_polity_id)

        h_vec = grid._bilerp(grid.hegemony, x_f, y_f)
        h_total = float(np.sum(h_vec))
        pol_weights: list[tuple[object, float]] = []
        if h_total > 0.05:
            for p_obj in grid.polities:
                ch = p_obj.channel_idx
                if ch < len(h_vec) and h_vec[ch] > 0.02:
                    pol_weights.append((p_obj, float(h_vec[ch]) / h_total))
            pol_weights.sort(key=lambda item: item[1], reverse=True)
            pol_weights = pol_weights[:2]

        macro_lingua = max(
            (p_obj for p_obj in grid.polities if getattr(p_obj, "standard_tier", 0) >= 2),
            key=lambda p_obj: p_obj.prestige / (1.0 + math.hypot(p_obj.x - x_f, p_obj.y - y_f) * 0.05),
            default=None,
        )

        lead_pol = pol_weights[0][0] if pol_weights else None
        sec_pol, sec_w = (pol_weights[1] if len(pol_weights) == 2 else (None, 0.0))

        # Tributary Suzerain superstrate + Trade Pact loan donors
        suzerain_pol = None
        trade_partner_pol = None
        if dom_polity is not None:
            for c in grid.contracts:
                if c.kind == "Tributary Vassalage" and c.party_b == dom_polity.id:
                    suzerain_pol = pol_by_id.get(c.party_a)
                elif c.kind == "Trade Pact" and (c.party_a == dom_polity.id or c.party_b == dom_polity.id):
                    other_id = c.party_b if c.party_a == dom_polity.id else c.party_a
                    cand_tp = pol_by_id.get(other_id)
                    if cand_tp is not None and (trade_partner_pol is None or cand_tp.prestige > trade_partner_pol.prestige):
                        trade_partner_pol = cand_tp

        if sec_pol is None and trade_partner_pol is not None:
            sec_pol = trade_partner_pol
            sec_w = 0.25 * float(cell["permeability"])

        taboo_old_ids = set(lead_pol.tabooed_words.keys()) if lead_pol else set()
        taboo_new_reasons = {new_id: reason for _, (new_id, reason) in lead_pol.tabooed_words.items()} if lead_pol else {}
        if taboo_new_reasons:
            id_to_idx_m = {w.id: i for i, w in enumerate(grid.lexical_manifold)}
            act_set = set(active_indices)
            for new_id in taboo_new_reasons:
                if new_id in id_to_idx_m and id_to_idx_m[new_id] not in act_set:
                    active_indices.append(id_to_idx_m[new_id])

        sample_ph = (
            [lead_pol.lexicon_phonemes.get(grid.lexical_manifold[i].id, grid.lexical_manifold[i].phonemes) for i in active_indices[:60]]
            if lead_pol else [grid.lexical_manifold[i].phonemes for i in active_indices[:60]]
        )
        act_v, act_c = extract_active_inventory_idx(sample_ph)

        living_words: list[Word] = []
        divergence_dists: list[float] = []
        is_suzerain_province = (suzerain_pol is not None) or (dom_polity is not None and not cell["polity"]["is_capital"] and dom_polity.is_standardized)
        dom_f = (dom_polity.focuses if dom_polity else None) or {}

        def prestige_score(w: Word) -> float:
            c, a, v, pot, dyn, soc, ext = w.vector.coords
            base_p = 0.45 * soc + 0.35 * pot + 0.20 * ext
            focus_tilt = (
                dom_f.get("Martial", 0.5) * (0.55 * pot + 0.45 * dyn)
                + dom_f.get("Civic", 0.5) * (0.60 * soc + 0.40 * c)
                + dom_f.get("Mercantile", 0.5) * (0.60 * ext + 0.40 * dyn)
                + dom_f.get("Ritual", 0.5) * (0.55 * v + 0.45 * soc)
                + dom_f.get("Pastoral", 0.5) * (0.55 * a + 0.45 * c)
            ) * 0.25
            return min(1.0, 0.78 * base_p + focus_tilt)

        cell_seed = ((ix * 73856093) ^ (iy * 19349663) ^ ((current_epoch // 4) * 2654435761)) & 0xFFFFFFFF

        def _warp_local(ph_seq: Sequence[Phoneme]) -> list[Phoneme]:
            warped = [
                Phoneme(np.clip(p.g + (phi_v if p.is_vowel else phi_c), 0.0, 1.0), duration=p.duration)
                for p in ph_seq
            ]
            return repair_phonemes(warped, profile=profile, max_passes=2)

        for idx_m in active_indices:
            w_base = grid.lexical_manifold[idx_m]
            if w_base.id in taboo_old_ids:
                continue

            presence_weight = float(pres[idx_m])
            base_phonemes = lead_pol.lexicon_phonemes.get(w_base.id, w_base.phonemes) if lead_pol else w_base.phonemes
            repaired = _warp_local(base_phonemes)
            if not repaired:
                continue

            if w_base.phonemes and w_base.generation_born == 0:
                divergence_dists.append(trajectory_distance(np.stack([p.g for p in repaired], axis=0), w_base.tensor[:, :9]))

            w_dial = w_base.copy()
            if lead_pol and w_base.id in lead_pol.lexicon_history:
                w_dial._history = [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in lead_pol.lexicon_history[w_base.id]]
            w_dial.phonemes = repaired
            w_dial.usage_frequency = round(max(0.01, float(presence_weight * w_base.usage_frequency * math.log1p(pop * 1.8) * 1.6 / (1.0 + 0.12 * len(repaired)))), 2)

            last_hist_form = render_and_extract_tones(w_dial._history[-1].tensor, directional_bias=h, is_tonal=has_tone)[0] if w_dial._history else ""
            cur_dial_form = render_and_extract_tones(w_dial.tensor, directional_bias=h, is_tonal=has_tone)[0]
            if cur_dial_form != last_hist_form:
                w_dial.record_evolution(epoch=current_epoch, new_phonemes=repaired, event=f"Dialect Reflex ({cell['settlement_tier']})", min_divergence=0.0, force=True)
            living_words.append(w_dial)

            w_rng = np.random.default_rng((cell_seed ^ (abs(w_base.id) * 83492791)) & 0xFFFFFFFF)
            p_dom = prestige_score(w_base)

            # 1. Border / Trade Pact Contact Loanword
            if sec_pol is not None and lead_pol is not None:
                prestige_ratio = sec_pol.prestige / (lead_pol.prestige + sec_pol.prestige + 1e-5)
                p_borrow = (
                    (1.0 - math.exp(-sec_w / 0.18))
                    * (1.0 / (1.0 + math.exp(-6.0 * (prestige_ratio - 0.44))))
                    * (1.0 / (1.0 + math.exp(-7.0 * (p_dom - 0.42))))
                )
                if w_rng.random() < p_borrow:
                    donor_raw = sec_pol.lexicon_phonemes.get(w_base.id, w_base.phonemes)
                    adapted_loan = adapt_phonemes_to_inventory(_warp_local(donor_raw), act_v, act_c, profile, rng=w_rng)
                    if adapted_loan:
                        loan_plain = render_and_extract_tones(np.stack([p.vector for p in adapted_loan], axis=0), directional_bias=h, is_tonal=has_tone)[1]
                        if loan_plain != w_dial.plain_form:
                            donor_form = render_and_extract_tones(np.stack([p.vector for p in donor_raw], axis=0), directional_bias=h, is_tonal=has_tone)[0]
                            src_name = sec_pol.name or f"Polity #{sec_pol.id}"
                            w_loan = Word(
                                word_id=-(abs(w_base.id) * 10 + 1),
                                vector=w_base.vector,
                                phonemes=adapted_loan,
                                derivation=DerivationRecord(
                                    root_family_id=w_base.derivation.root_family_id,
                                    derivation_type=DerivationType.LOANWORD,
                                    local_parent_ids=(w_base.id,),
                                    provenance=LoanProvenance(
                                        source_language=src_name, donor_word_id=w_base.id,
                                        donor_form_at_borrowing=donor_form, donor_vector_at_borrowing=w_base.vector,
                                        generation_borrowed=current_epoch,
                                    ),
                                ),
                                category=w_base.category,
                                usage_frequency=round(max(0.01, w_dial.usage_frequency * min(0.95, 0.4 + sec_w)), 2),
                                generation_born=current_epoch,
                                history=[PhoneticHistoryEntry(epoch=current_epoch, tensor=np.stack([p.vector for p in adapted_loan], axis=0), event=f"Borrowed from {src_name} (/{donor_form}/)")],
                            )
                            living_words.append(w_loan)

            # 2. Diglossic Superstrate / Classical / Suzerain Fealty Doublet
            sup_pol = (
                suzerain_pol if (suzerain_pol is not None and (w_base.id in suzerain_pol.canonical_roots or w_base.id in suzerain_pol.lexicon_phonemes))
                else (dom_polity if (dom_polity and dom_polity.is_standardized and w_base.id in dom_polity.canonical_roots)
                else (macro_lingua if (macro_lingua and w_base.id in macro_lingua.canonical_roots) else None))
            )
            if sup_pol is not None:
                prox = 1.0 / (1.0 + math.hypot(sup_pol.x - x_f, sup_pol.y - y_f) * 0.08)
                p_diglossia = sup_pol.centralization * prox * cell["permeability"] * (1.0 / (1.0 + math.exp(-7.0 * (p_dom - 0.45))))
                if w_rng.random() < p_diglossia:
                    canon_ph = sup_pol.classical_roots.get(w_base.id) or sup_pol.canonical_roots.get(w_base.id) or sup_pol.lexicon_phonemes.get(w_base.id)
                    if canon_ph:
                        adapted_sup = adapt_phonemes_to_inventory(canon_ph, act_v, act_c, profile, rng=w_rng, fidelity_mean=0.90)
                        if adapted_sup:
                            sup_plain = render_and_extract_tones(np.stack([p.vector for p in adapted_sup], axis=0), directional_bias=h, is_tonal=has_tone)[1]
                            if sup_plain != w_dial.plain_form:
                                sup_form = render_and_extract_tones(np.stack([p.vector for p in canon_ph], axis=0), directional_bias=h, is_tonal=has_tone)[0]
                                is_classical = w_base.id in sup_pol.classical_roots
                                src_label = f"{sup_pol.name or 'Imperial'} ({'Classical' if is_classical else ('Suzerain' if sup_pol is suzerain_pol else 'Standard')})"
                                sup_ep = sup_pol.standard_epoch or current_epoch
                                w_sup = Word(
                                    word_id=-(abs(w_base.id) * 10 + (2 if is_classical else 3)),
                                    vector=w_base.vector,
                                    phonemes=adapted_sup,
                                    derivation=DerivationRecord(
                                        root_family_id=w_base.derivation.root_family_id,
                                        derivation_type=DerivationType.LOANWORD,
                                        local_parent_ids=(w_base.id,),
                                        provenance=LoanProvenance(
                                            source_language=src_label, donor_word_id=w_base.id,
                                            donor_form_at_borrowing=sup_form, donor_vector_at_borrowing=w_base.vector,
                                            generation_borrowed=sup_ep,
                                        ),
                                    ),
                                    category=w_base.category,
                                    usage_frequency=round(max(0.01, w_dial.usage_frequency * (0.85 if is_classical else 1.05)), 2),
                                    generation_born=sup_ep,
                                    history=[PhoneticHistoryEntry(epoch=sup_ep, tensor=np.stack([p.vector for p in adapted_sup], axis=0), event=f"Diglossic loan from {src_label} (/{sup_form}/)")],
                                )
                                living_words.append(w_sup)

        if not living_words:
            res = _uninhabited(cell, current_epoch, nearby_landmarks, "Silent Settlement", "No active lexicon at this cell.")
            grid._probe_cache[cache_key] = res
            return res

        grid._probe_words_cache[cache_key] = {w.id: w for w in living_words}
        for w_loc in living_words:
            form_w, plain_w, _ = render_and_extract_tones(w_loc.tensor, directional_bias=h, is_tonal=has_tone)
            w_loc._form, w_loc._plain_form = form_w, plain_w
            dialect_lang.add_word(w_loc)

        ancestor_root_map = {w.id: w for w in grid.lexical_manifold}
        paradigm = GrammarEngine.discover_grammar_system(dialect_lang)
        total_virtual_vocab = VirtualLexiconEngine.estimate_total_vocabulary(living_words, dialect_lang, paradigm)
        virtual_entries = VirtualLexiconEngine.generate_virtual_sample(
            living_words, dialect_lang, paradigm, max_entries=90, epoch=current_epoch, ancestor_map=ancestor_root_map
        )
        virtual_gloss_map: dict[int, str] = {}
        for w_virt, v_gloss in virtual_entries:
            f_v, p_v, _ = render_and_extract_tones(w_virt.tensor, directional_bias=h, is_tonal=has_tone)
            w_virt._form, w_virt._plain_form = f_v, p_v
            virtual_gloss_map[w_virt.id] = v_gloss
            living_words.append(w_virt)
            grid._probe_words_cache[cache_key][w_virt.id] = w_virt

        vowels, consonants = dialect_lang.extract_phonemic_inventory(paradigm=paradigm)

        counts = Counter()
        grouped: dict[str, dict[str, dict]] = {}
        if has_tone:
            tone_names = {
                "˥": "High (55)", "˦": "Mid-High (44)", "˧": "Mid (33)", "˨": "Mid-Low (22)", "˩": "Low (11)",
                "˥˩": "Falling (51)", "˦˨": "Mid-Falling (42)", "˧˩": "Low-Falling (31)",
                "˩˥": "Rising (15)", "˨˦": "Mid-Rising (24)", "˧˥": "High-Rising (35)",
                "˧˦˧": "Peaking (343)", "˨˩˦": "Dipping (214)", "˦˧": "High-Fall (43)",
            }
            total_syl_tones = 0
            for w in living_words:
                syl_tones = re.findall(r"[˩˨˧˦˥]+", w.form)
                for t_sym in syl_tones:
                    counts[t_sym] += 1
                    total_syl_tones += 1
                if syl_tones:
                    tone_sig = "-".join(syl_tones)
                    gloss_w = virtual_gloss_map.get(w.id) or SemanticTranslator.translate(w, dialect_lang)
                    grouped.setdefault(w.plain_form, {}).setdefault(tone_sig, {"form": w.form, "gloss": gloss_w, "tone": tone_sig})
            tones_inv = [
                {"symbol": sym, "name": tone_names.get(sym, f"Contour ({sym})"), "frequency": round((cnt / max(1, total_syl_tones)) * 100, 1)}
                for sym, cnt in counts.most_common(8) if cnt >= 2
            ]
            tone_pairs = [{"base": base, "variants": list(t_map.values())[:3]} for base, t_map in grouped.items() if len(t_map) >= 2][:6]
        else:
            tones_inv, tone_pairs = [], []

        pol = cell["polity"]
        if dom_polity and not dom_polity.name:
            if math.hypot(x_f - dom_polity.x, y_f - dom_polity.y) > 0.5:
                cls.evoke_pixel_dialect(grid, float(dom_polity.x), float(dom_polity.y), epoch=current_epoch)
            if not dom_polity.name:
                capital_anchor = min(living_words, key=lambda w: w.vector.distance_to(SemanticSpace.PERSON))
                dom_polity.name = f"{dom_polity.government_type} of {capital_anchor.form.capitalize()}"
                dom_polity.literal_meaning = f"Authority of {SemanticTranslator.translate(capital_anchor, dialect_lang)}"
            pol["name"], pol["literal_meaning"] = dom_polity.name, dom_polity.literal_meaning

        true_nouns = [w for w in living_words if w.id > 0 and w.category == LexicalCategory.CONTENT_OPEN and SemanticTranslator.get_pos(w.vector) == "Noun"]
        true_verbs = [w for w in living_words if w.id > 0 and w.category == LexicalCategory.CONTENT_OPEN and SemanticTranslator.get_pos(w.vector) == "Verb"]
        sample_noun = true_nouns[0] if true_nouns else living_words[0]
        sample_verb = true_verbs[0] if true_verbs else living_words[0]

        lexicon_payload = []
        word_energies = []
        seen_pairs: set[tuple[str, str]] = set()
        gloss_counts: Counter = Counter()

        for w in living_words:
            is_virtual = w.id in virtual_gloss_map
            is_taboo = w.id in taboo_new_reasons
            gloss = virtual_gloss_map[w.id] if is_virtual else SemanticTranslator.translate(w, dialect_lang)
            if (w.form, gloss) in seen_pairs:
                continue
            seen_pairs.add((w.form, gloss))
            gloss_counts[gloss] += 1

            prov = w.derivation.provenance
            is_loan = w.derivation.derivation_type == DerivationType.LOANWORD and prov is not None
            if is_virtual:
                stratum = "Productive (Virtual)"
            elif is_taboo:
                stratum = f"Shibboleth ({taboo_new_reasons[w.id]})"
            elif is_loan:
                stratum = f"Loanword ← {prov.source_language} (/{prov.donor_form_at_borrowing}/)"
            elif dom_polity and dom_polity.is_standardized and w.id in dom_polity.canonical_roots:
                stratum = "Superstrate (Imperial)"
            else:
                stratum = "Vernacular Substrate"

            if w.derivation.parent_snapshots:
                root_form_str = " + ".join(ps.form_at_coinage for ps in w.derivation.parent_snapshots)
            else:
                root_form_str = ancestor_root_map.get(w.id, w).form

            citation_display, _, gram_info = GrammarEngine.get_citation_presentation(w, dialect_lang, paradigm)
            pos_label = gram_info.get("pos") or GrammarEngine.get_part_of_speech(w)
            e_w = float(word_energy(w, profile=profile, env=env))
            word_energies.append(e_w)

            lexicon_payload.append({
                "id": w.id,
                "form": w.form,
                "citation_form": citation_display,
                "root_form": root_form_str,
                "plain": w.plain_form,
                "gloss": gloss,
                "pos": pos_label,
                "grammar_info": gram_info,
                "is_doublet": (not is_virtual) and (gloss_counts[gloss] > 1),
                "is_loanword": is_loan,
                "is_taboo_coinage": is_taboo,
                "taboo_reason": taboo_new_reasons.get(w.id, ""),
                "is_virtual": is_virtual,
                "is_archaic": bool(w.is_archaic),
                "stratification": stratum,
                "energy_cost": round(e_w, 2),
                "usage_frequency": w.usage_frequency,
                "history": w.get_history_log(directional_bias=h),
            })

        dialect_label = pol["name"] if pol["dominant_id"] >= 0 else "Autonomous Dialect Continuum"
        if cell["is_danger_zone"]:
            status_label = "Contested Frontier [Active Conflict]"
        elif suzerain_pol is not None:
            status_label = f"Tributary Vassal [Suzerain: {suzerain_pol.name}]"
        elif is_suzerain_province:
            status_label = f"Vassal Province [Superstrate: {dom_polity.name}]"
        elif pol["dominant_id"] >= 0:
            status_label = f"Sovereign Core [{dom_polity.government_type}]"
        else:
            status_label = "Independent Clan Territory"

        mean_div = float(np.mean(divergence_dists)) if divergence_dists else 0.0
        cradle_intell = round(float(np.clip(math.exp(-1.6 * mean_div), 0.05, 1.0)), 3)

        res = {
            "is_water": False, "is_uninhabited": False, "coordinates": (cell["x"], cell["y"]), "epoch": current_epoch,
            "dialect_name": f"{dialect_label} — {status_label}",
            "geography": {
                "elevation": cell["elevation"], "temperature": cell["temperature"],
                "humidity": cell["humidity"], "vegetation": cell["vegetation"],
                "fauna": cell["fauna"], "terrain_permeability": cell["permeability"],
                "nearby_landmarks": nearby_landmarks,
            },
            "demographics": {
                "population": max(25, int(round(4200.0 * (pop ** 2.25) * (1.0 + 0.16 * cell["infrastructure"])))),
                "raw_pop": pop,
                "carrying_capacity": cell["carrying_capacity"],
                "infrastructure": cell["infrastructure"],
                "settlement_tier": cell["settlement_tier"],
                "net_calories": cell["net_calories"],
                "prestige": cell["prestige"],
            },
            "polity": pol,
            "onomastics": {
                "ruler": dom_polity.ruler.to_dict() if (dom_polity and dom_polity.ruler) else None,
                "pantheon": [g.to_dict() for g in dom_polity.pantheon] if dom_polity else [],
                "creatures": [c.to_dict() for c in dom_polity.creatures] if dom_polity else [],
            },
            "cultural_attention": cell["attention"],
            "typology": {
                "word_order": profile.dominant_word_order, "head_directionality": h,
                "synthesis_index": s_idx, "syllable_complexity": s_comp,
                "morphological_strategy": paradigm.verb_classes[0].morph_strategy.capitalize() if paradigm.verb_classes else "Analytic",
                "alignment": GrammarEngine.get_alignment_system(dialect_lang),
                "article_system": paradigm.article_system, "number_system": paradigm.number_system,
                "numeral_radix": paradigm.numeral_chain.name,
                "noun_classes": [c.label for c in paradigm.noun_classes],
                "tone_system": f"Tonal ({len(tones_inv)} Tones)" if has_tone else "Non-Tonal",
            },
            "phonology": {
                "vowels": vowels, "consonants": consonants, "total_phonemes": len(vowels) + len(consonants),
                "has_ejectives": any("ʼ" in c for c in consonants),
                "has_implosives": any(c in {"ɓ", "ɗ", "ɠ", "ʄ"} for c in consonants),
                "has_pharyngealized": any("ˁ" in c for c in consonants),
                "has_tones": has_tone,
                "tone_inventory": tones_inv,
                "minimal_tone_pairs": tone_pairs,
                "nonpulmonic_segments": inventory_size(living_words)["nonpulmonic"],
                "mean_word_energy": round(float(np.mean(word_energies)), 2),
                "has_evolved_phonology": any(bool(p_obj.lexicon_phonemes) for p_obj, _ in pol_weights),
            },
            "noun_paradigm": {
                "noun": sample_noun.form,
                "noun_gloss": SemanticTranslator.translate(sample_noun, dialect_lang),
                "title_display": f"«{SemanticTranslator.translate(sample_noun, dialect_lang)}» /{sample_noun.form}/",
                "alignment": GrammarEngine.get_alignment_system(dialect_lang),
                "table": GrammarEngine.get_noun_declension_table(sample_noun, dialect_lang, paradigm),
            },
            "verb_paradigm": {
                "verb": sample_verb.form,
                "verb_gloss": SemanticTranslator.translate(sample_verb, dialect_lang),
                "title_display": f"«{SemanticTranslator.translate(sample_verb, dialect_lang)}» {GrammarEngine.get_infinitive_form(sample_verb, dialect_lang, paradigm)}",
                "table": GrammarEngine.get_verb_conjugation_table(sample_verb, dialect_lang, paradigm),
            },
            "pronouns": {k: f"/{GrammarEngine.render_surface(v, dialect_lang)}/" for k, v in paradigm.pronouns.items()},
            "numerals": {val: GrammarEngine.format_numeral(val, dialect_lang, paradigm) for val in range(1, paradigm.numeral_chain.primary_base + 3)},
            "vocabulary_stats": {
                "total_lexicon_size": total_virtual_vocab,
                "core_roots_count": len(living_words) - len(virtual_entries),
                "displayed_sample": len(lexicon_payload),
            },
            "lexicon": lexicon_payload,
            "cradle_intelligibility": cradle_intell,
        }
        grid._probe_cache[cache_key] = res
        return res