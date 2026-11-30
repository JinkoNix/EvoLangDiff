"""
onomastics.py — Toponymy (Cities, Villages, Rivers, Lakes, Mountains, Hills, Plains),
Sovereign Onomastics (Rulers, Pantheon, Mythic Creatures), and Linguistic Taboos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
import numpy as np

from gpu_accelerator import GPUSemanticEngine
from language import LanguageProfile, inventory_counts
from lexicon import LexiconGenerator, adapt_phonemes_to_inventory, extract_active_inventory_idx
from phonetics import render_word_trajectory, trajectory_distance
from semantics import DerivationRecord, DerivationType, SemanticSpace, SemanticVector
from word import LexicalCategory, Phoneme, PhoneticHistoryEntry, Word, repair_phonemes


@dataclass
class ProperName:
    role: str
    title: str
    name: str
    gloss: str
    phonemes: list[Phoneme] = field(default_factory=list)
    epoch_coined: int = 0
    origin_culture_id: int = -1
    etymology_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "role": self.role, "title": self.title, "name": self.name,
            "gloss": self.gloss, "etymology": self.etymology_log[-1] if self.etymology_log else "",
        }


@dataclass
class Landmark:
    id: int
    name_endonym: str
    gloss: str
    feature_type: str
    x: float
    y: float
    source_culture_id: int
    epoch_named: int
    semantic_vector: list[float]
    infrastructure_level: float = 1.0
    is_named: bool = False
    phonemes: list[Phoneme] = field(default_factory=list)
    substrate_name: str = ""
    etymology_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name_endonym, "gloss": self.gloss,
            "feature_type": self.feature_type, "x": round(float(self.x), 2), "y": round(float(self.y), 2),
            "source_culture_id": self.source_culture_id, "epoch_named": self.epoch_named,
            "semantic_vector": [round(float(v), 2) for v in self.semantic_vector],
            "infrastructure": round(float(self.infrastructure_level), 1),
            "substrate_name": self.substrate_name,
            "etymology": self.etymology_log[-1] if self.etymology_log else "",
        }


class OnomasticsEngine:
    @classmethod
    def name_landmark(cls, grid, lm: Landmark, owner_id: int) -> None:
        if lm.is_named or not grid.lexical_manifold:
            return
        from translator import SemanticTranslator

        ix, iy = int(np.clip(round(lm.x), 0, grid.W - 1)), int(np.clip(round(lm.y), 0, grid.H - 1))
        elev, disch = float(grid.elev[iy, ix]), float(grid.discharge[iy, ix])
        is_coastal = bool(np.any(grid.elev[max(0, iy - 2) : iy + 3, max(0, ix - 2) : ix + 3] <= 0.0))

        anchor_by_type = {
            "mountain": np.array([0.96, 0.15, 0.50, 0.92, 0.10, 0.05, 0.85], dtype=np.float32),
            "hill":     np.array([0.92, 0.25, 0.60, 0.65, 0.20, 0.15, 0.65], dtype=np.float32),
            "river":    np.array([0.96, 0.05, 0.70, 0.55, 0.85, 0.10, 0.80], dtype=np.float32),
            "lake":     np.array([0.95, 0.05, 0.72, 0.35, 0.30, 0.10, 0.72], dtype=np.float32),
            "plain":    np.array([0.90, 0.35, 0.78, 0.35, 0.25, 0.20, 0.85], dtype=np.float32),
        }
        if lm.feature_type in anchor_by_type:
            base_anchor = anchor_by_type[lm.feature_type]
        elif is_coastal:
            base_anchor = np.array([0.95, 0.25, 0.70, 0.65, 0.70, 0.20, 0.90], dtype=np.float32)
        elif disch > 0.8:
            base_anchor = np.array([0.96, 0.08, 0.70, 0.45, 0.78, 0.12, 0.76], dtype=np.float32)
        elif elev > 0.35:
            base_anchor = np.array([0.96, 0.05, 0.55, 0.85, 0.22, 0.15, 0.55], dtype=np.float32)
        else:
            base_anchor = np.array([0.92, 0.42, 0.72, 0.52, 0.35, 0.25, 0.55], dtype=np.float32)

        target_vec = SemanticVector(*np.clip(base_anchor + grid.rng.normal(0.0, 0.18, size=7), 0.05, 0.98))
        n = len(grid.lexical_manifold)
        pres = grid.get_presence_column(ix, iy)
        cand_idx = np.where(pres > 0.03)[0]
        raw_cands = [grid.lexical_manifold[int(i)] for i in cand_idx] if len(cand_idx) > 0 else grid.lexical_manifold[:min(40, n)]
        cands = [w for w in raw_cands if w.category == LexicalCategory.CONTENT_OPEN and len(w.phonemes) <= 5 and SemanticTranslator.get_pos(w.vector) != "Particle"] or raw_cands

        used_names = {o.name_endonym.lower() for o in grid.landmarks.values() if o.name_endonym}
        used_glosses = {o.gloss.split(" (")[0] for o in grid.landmarks.values() if o.gloss}
        ranked = sorted(cands, key=lambda w: w.vector.distance_to(target_vec))
        dom_pol = next((p for p in grid.polities if p.id == owner_id), None)
        h_val = float(grid.typology[iy, ix, 0])
        prof_site = LanguageProfile(name=f"Site_{ix}_{iy}", head_directionality=h_val, synthesis_index=float(grid.typology[iy, ix, 1]), syllable_complexity=float(grid.typology[iy, ix, 2]))

        phi = grid.phonetic_bias[iy, ix] + grid.phonetic_drift_field[iy, ix]
        phi_v = phi.copy(); phi_v[7], phi_v[8] = 0.0, 0.0
        phi_c = phi.copy(); phi_c[4] *= 0.25

        def _realize(w_obj: Word) -> list[Phoneme]:
            ph_list = dom_pol.lexicon_phonemes.get(w_obj.id, w_obj.phonemes) if dom_pol else w_obj.phonemes
            return [Phoneme(np.clip(p.g + (phi_v if p.is_vowel else phi_c), 0.0, 1.0), duration=p.duration) for p in ph_list]

        head_anchor_map = {
            "city": SemanticVector(0.95, 0.20, 0.72, 0.65, 0.15, 0.80, 0.65),
            "village": SemanticVector(0.95, 0.25, 0.75, 0.50, 0.15, 0.75, 0.50),
            "river": SemanticVector(1.00, 0.00, 0.70, 0.50, 0.80, 0.10, 0.80),
            "lake": SemanticVector(0.95, 0.00, 0.60, 0.40, 0.30, 0.10, 0.60),
            "mountain": SemanticVector(1.00, 0.00, 0.50, 0.95, 0.00, 0.00, 0.85),
            "hill": SemanticVector(1.00, 0.00, 0.55, 0.70, 0.10, 0.05, 0.65),
            "plain": SemanticVector(0.95, 0.10, 0.65, 0.40, 0.10, 0.10, 0.80),
        }
        head_pool = sorted(cands, key=lambda w: w.vector.distance_to(head_anchor_map.get(lm.feature_type, base_anchor)))[:5]
        chosen_ph, chosen_name, chosen_gloss = [], "", ""

        for w_feat in ranked[:16]:
            feat_gloss = SemanticTranslator.translate_vector_compositional(w_feat.vector)
            feat_ph = _realize(w_feat)
            if head_pool and grid.rng.random() < (0.75 if lm.feature_type in ("city", "village") else 0.55):
                head_w = head_pool[int(grid.rng.integers(min(3, len(head_pool))))]
                if head_w.id != w_feat.id:
                    head_gloss = SemanticTranslator.translate_vector_compositional(head_w.vector)
                    head_ph = _realize(head_w)
                    s1, s2 = feat_ph[:3], head_ph[:3]
                    comp_ph = repair_phonemes((s1 + s2) if h_val < 0.50 else (s2 + s1), profile=prof_site, max_passes=2)
                    if comp_ph:
                        form_c, _ = render_word_trajectory(np.stack([p.vector for p in comp_ph], axis=0), directional_bias=h_val)
                        cand_name, cand_gloss = form_c.replace("ˈ", "").capitalize(), f"{feat_gloss}-{head_gloss}"
                        if cand_name.lower() not in used_names and cand_gloss not in used_glosses:
                            chosen_ph, chosen_name, chosen_gloss = comp_ph, cand_name, cand_gloss
                            break
            form_f, _ = render_word_trajectory(np.stack([p.vector for p in feat_ph], axis=0), directional_bias=h_val)
            cand_name = form_f.replace("ˈ", "").capitalize()
            if cand_name.lower() not in used_names and feat_gloss not in used_glosses:
                chosen_ph, chosen_name, chosen_gloss = feat_ph, cand_name, feat_gloss
                break

        if not chosen_name:
            w_fb = ranked[0]
            chosen_ph = _realize(w_fb)
            chosen_name = render_word_trajectory(np.stack([p.vector for p in chosen_ph], axis=0), directional_bias=h_val)[0].replace("ˈ", "").capitalize()
            chosen_gloss = SemanticTranslator.translate_vector_compositional(w_fb.vector)

        lm.phonemes = chosen_ph
        lm.name_endonym = chosen_name
        if not lm.substrate_name:
            lm.substrate_name = lm.name_endonym
        lm.gloss = f"{chosen_gloss} ({lm.feature_type})"
        lm.etymology_log.append(f"Ep {grid.epoch}: Named '{lm.name_endonym}' ({lm.gloss}) by Polity #{owner_id}")
        lm.is_named = True

    @classmethod
    def conquer_or_adapt_landmark(cls, grid, lm: Landmark, owner_id: int, px: int, py: int) -> None:
        if owner_id < 0 or owner_id == lm.source_culture_id or not lm.phonemes:
            return
        conq_pol = next((p for p in grid.polities if p.id == owner_id), None)
        if conq_pol and conq_pol.lexicon_phonemes:
            is_deep = lm.feature_type in ("mountain", "river")
            is_mid = lm.feature_type in ("lake", "hill", "plain")
            martial = conq_pol.focuses.get("Martial", 0.5) if conq_pol.focuses else 0.5
            p_replace = (0.04 if is_deep else (0.14 if is_mid else 0.30)) * conq_pol.centralization * (0.6 + 0.6 * martial)
            p_adapt = 1.0 / (1.0 + math.exp(-4.0 * (conq_pol.centralization - (0.50 if is_deep else 0.35))))

            if grid.rng.random() < p_replace and (conq_pol.ruler or conq_pol.pantheon):
                eponym = conq_pol.ruler if (conq_pol.ruler and grid.rng.random() < 0.60) else (conq_pol.pantheon[0] if conq_pol.pantheon else None)
                if eponym and eponym.phonemes:
                    old_name = lm.name_endonym
                    prof_c = LanguageProfile(name=f"Site_{px}_{py}", head_directionality=float(grid.typology[py, px, 0]), synthesis_index=float(grid.typology[py, px, 1]), syllable_complexity=float(grid.typology[py, px, 2]))
                    new_ph = repair_phonemes(list(eponym.phonemes[:4]) + list(lm.phonemes[:2]), profile=prof_c, max_passes=2)
                    if new_ph:
                        lm.phonemes = new_ph
                        lm.name_endonym = render_word_trajectory(np.stack([p.vector for p in new_ph], axis=0), directional_bias=prof_c.head_directionality)[0].replace("ˈ", "").capitalize()
                        lm.gloss = f"{eponym.gloss}-seat ({lm.feature_type})"
                        lm.etymology_log.append(f"Ep {grid.epoch}: Renamed '{lm.name_endonym}' after {eponym.title} {eponym.name} (replacing '{old_name}')")
            elif grid.rng.random() < p_adapt:
                act_v, act_c = extract_active_inventory_idx(list(conq_pol.lexicon_phonemes.values())[:50])
                prof_c = LanguageProfile(name=f"Site_{px}_{py}", head_directionality=float(grid.typology[py, px, 0]), synthesis_index=float(grid.typology[py, px, 1]), syllable_complexity=float(grid.typology[py, px, 2]))
                adapted = adapt_phonemes_to_inventory(lm.phonemes, act_v, act_c, prof_c, rng=grid.rng)
                if adapted:
                    old_name = lm.name_endonym
                    lm.phonemes = adapted
                    lm.name_endonym = render_word_trajectory(np.stack([p.vector for p in adapted], axis=0), directional_bias=prof_c.head_directionality)[0].replace("ˈ", "").capitalize()
                    if lm.name_endonym != old_name:
                        lm.etymology_log.append(f"Ep {grid.epoch}: Adapted '{old_name}' → '{lm.name_endonym}' under Polity #{owner_id} (substrate '{lm.substrate_name}')")
        lm.source_culture_id = owner_id

    @classmethod
    def discover_and_update_landmarks(cls, grid) -> None:
        ch_map = grid._channel_to_polity()
        tot_heg = np.sum(grid.hegemony, axis=-1)
        dom_chs = np.where(tot_heg > 0.25, np.argmax(grid.hegemony, axis=-1), -1)
        tc = grid._ensure_terrain_cache()

        trade_node = (1.0 + 1.15 * tc["river_conduit"] + 1.10 * tc["coast_edge"] + 1.40 * tc["river_conduit"] * tc["coast_edge"])
        attract = grid.pop * np.log1p(np.maximum(0.0, grid.infrastructure)) * trade_node
        grad_ay, grad_ax = np.gradient(attract)

        def _float_pos(px: int, py: int) -> tuple[float, float]:
            gx, gy = float(grad_ax[py, px]), float(grad_ay[py, px])
            gnorm = math.hypot(gx, gy) + 1e-5
            dx = float(np.clip((gx / gnorm) * 0.30 + grid.rng.normal(0.0, 0.24), -0.46, 0.46))
            dy = float(np.clip((gy / gnorm) * 0.30 + grid.rng.normal(0.0, 0.24), -0.46, 0.46))
            fx, fy = float(np.clip(px + dx, 0.2, grid.W - 1.2)), float(np.clip(py + dy, 0.2, grid.H - 1.2))
            for lk in grid.lakes:
                dl = math.hypot(fx - lk.x, fy - lk.y)
                if dl < lk.radius + 0.65:
                    ang = math.atan2(fy - lk.y, fx - lk.x)
                    fx = float(np.clip(lk.x + math.cos(ang) * (lk.radius + 0.65), 0.2, grid.W - 1.2))
                    fy = float(np.clip(lk.y + math.sin(ang) * (lk.radius + 0.65), 0.2, grid.H - 1.2))
            return (float(px), float(py)) if grid.elev[int(round(fy)), int(round(fx))] <= 0.01 else (fx, fy)

        def _add_lm(ftype: str, fx: float, fy: float, infra: float = 1.0) -> Landmark:
            ix, iy = int(np.clip(round(fx), 0, grid.W - 1)), int(np.clip(round(fy), 0, grid.H - 1))
            owner_pol = ch_map.get(int(dom_chs[iy, ix]))
            owner_id = owner_pol.id if owner_pol else -1
            new_lm = Landmark(
                id=grid.next_landmark_id, name_endonym="", gloss="", feature_type=ftype,
                x=float(fx), y=float(fy), source_culture_id=owner_id, epoch_named=grid.epoch,
                semantic_vector=grid.evaluate_site_semantic_vector(float(fx), float(fy)),
                infrastructure_level=infra,
            )
            cls.name_landmark(grid, new_lm, owner_id)
            grid.landmarks[grid.next_landmark_id] = new_lm
            grid.next_landmark_id += 1
            return new_lm

        # 1. Cities & Ports
        is_city = (grid.elev > 0.0) & (((grid.infrastructure >= 2.2) & (grid.pop >= 1.10)) | ((tc["coast_edge"] > 0.30) & (grid.infrastructure >= 1.4) & (grid.pop >= 0.75)))
        py_arr, px_arr = np.nonzero(is_city)
        if len(py_arr) > 0:
            order = np.argsort(-(attract[py_arr, px_arr] * grid.rng.uniform(0.80, 1.20, size=len(py_arr))))
            py_arr, px_arr = py_arr[order], px_arr[order]
        for py, px in zip(py_arr, px_arr):
            is_port = float(tc["coast_edge"][py, px]) > 0.30
            ex = next((lm for lm in grid.landmarks.values() if lm.feature_type == "city" and math.hypot(lm.x - px, lm.y - py) < (2.9 if is_port else 4.6)), None)
            if ex is not None:
                ex.infrastructure_level = float(grid.infrastructure[py, px])
                continue
            nv = next((lm for lm in grid.landmarks.values() if lm.feature_type == "village" and math.hypot(lm.x - px, lm.y - py) < 2.5), None)
            if nv is not None:
                nv.feature_type = "city"
                nv.infrastructure_level = float(grid.infrastructure[py, px])
                nv.gloss = nv.gloss.replace("(village)", "(city)")
                nv.etymology_log.append(f"Ep {grid.epoch}: Expanded from village to {'port city' if is_port else 'walled city'}")
                grid.new_city_events.append({"x": nv.x, "y": nv.y, "name": nv.name_endonym or "City", "color": [255, 215, 0]})
                continue
            if any(math.hypot(lk.x - px, lk.y - py) < (lk.radius + 0.6) for lk in grid.lakes):
                continue
            fx, fy = _float_pos(int(px), int(py))
            c_lm = _add_lm("city", fx, fy, float(grid.infrastructure[py, px]))
            grid.new_city_events.append({"x": fx, "y": fy, "name": c_lm.name_endonym or "Settlement", "color": [255, 215, 0]})

        # 2. Agrarian & Fishing Villages
        is_ff = (grid.cropland > 0.12) | (tc["coast_edge"] > 0.30) | (grid.discharge > 0.6)
        vy_arr, vx_arr = np.nonzero((grid.infrastructure >= 1.05) & (grid.pop >= 0.55) & (grid.elev > 0.0) & is_ff)
        if len(vy_arr) > 0:
            v_ord = np.argsort(-(attract[vy_arr, vx_arr] * grid.rng.uniform(0.65, 1.35, size=len(vy_arr))))
            vy_arr, vx_arr = vy_arr[v_ord], vx_arr[v_ord]
        for py, px in zip(vy_arr, vx_arr):
            richness = min(1.0, float(grid.cropland[py, px]) * 1.5 + float(tc["river_conduit"][py, px]) * 0.4 + float(tc["coast_edge"][py, px]) * 0.45)
            if grid.rng.random() > (1.0 / (1.0 + math.exp(-3.0 * (richness - 0.35)))):
                continue
            min_gap = max(1.5, 4.8 - 3.0 * richness + float(grid.rng.normal(0.0, 0.55)))
            if any(lm.feature_type in ("city", "village") and math.hypot(lm.x - px, lm.y - py) < min_gap for lm in grid.landmarks.values()):
                continue
            if any(math.hypot(lk.x - px, lk.y - py) < (lk.radius + 0.8) for lk in grid.lakes):
                continue
            fx, fy = _float_pos(int(px), int(py))
            _add_lm("village", fx, fy, float(grid.infrastructure[py, px]))

        # 3. Lakes, Rivers, Mountains, Hills & Plains (with cross-layer clearance)
        for lk in grid.lakes:
            if not any(lm.feature_type == "lake" and math.hypot(lm.x - lk.x, lm.y - lk.y) < 2.4 for lm in grid.landmarks.values()):
                _add_lm("lake", lk.x, lk.y)

        for path in grid.river_paths:
            if len(path) >= 8:
                cands = path[len(path) // 4 : (3 * len(path)) // 4]
                best_pt = max(cands, key=lambda pt: min((math.hypot(lm.x - pt[0], lm.y - pt[1]) for lm in grid.landmarks.values() if lm.feature_type in ("city", "village", "lake", "river")), default=99.0))
                if not any(lm.feature_type == "river" and math.hypot(lm.x - best_pt[0], lm.y - best_pt[1]) < 5.5 for lm in grid.landmarks.values()) and not any(lm.feature_type in ("city", "village", "lake") and math.hypot(lm.x - best_pt[0], lm.y - best_pt[1]) < 2.4 for lm in grid.landmarks.values()):
                    _add_lm("river", float(best_pt[0]), float(best_pt[1]))

        pad_e = np.pad(grid.elev, 1, mode='edge')
        is_peak = (grid.elev >= pad_e[:-2, 1:-1]) & (grid.elev >= pad_e[2:, 1:-1]) & (grid.elev >= pad_e[1:-1, :-2]) & (grid.elev >= pad_e[1:-1, 2:])
        for py, px in zip(*np.nonzero(is_peak & (grid.elev > 0.50))):
            if not any((lm.feature_type == "mountain" and math.hypot(lm.x - px, lm.y - py) < 3.8) or (lm.feature_type in ("city", "village", "lake") and math.hypot(lm.x - px, lm.y - py) < 2.2) for lm in grid.landmarks.values()):
                _add_lm("mountain", float(px), float(py))

        for py, px in zip(*np.nonzero(is_peak & (grid.elev >= 0.22) & (grid.elev <= 0.50))):
            if not any((lm.feature_type in ("hill", "mountain") and math.hypot(lm.x - px, lm.y - py) < 4.2) or (lm.feature_type in ("city", "village", "lake", "river") and math.hypot(lm.x - px, lm.y - py) < 2.2) for lm in grid.landmarks.values()):
                _add_lm("hill", float(px), float(py))

        pl_y, pl_x = np.nonzero((grid.elev > 0.03) & (grid.elev < 0.22) & (grid.slope < 0.045) & (grid.veg > 0.25))
        for py, px in zip(pl_y[::3], pl_x[::3]):
            if not any((lm.feature_type == "plain" and math.hypot(lm.x - px, lm.y - py) < 8.0) or (lm.feature_type in ("city", "village", "lake", "river", "hill") and math.hypot(lm.x - px, lm.y - py) < 3.0) for lm in grid.landmarks.values()):
                _add_lm("plain", float(px), float(py))

        for lm in grid.landmarks.values():
            ix, iy = int(np.clip(round(lm.x), 0, grid.W - 1)), int(np.clip(round(lm.y), 0, grid.H - 1))
            owner_pol = ch_map.get(int(dom_chs[iy, ix]))
            owner_id = owner_pol.id if owner_pol else -1
            if owner_id >= 0 and owner_id != lm.source_culture_id:
                cls.conquer_or_adapt_landmark(grid, lm, owner_id, ix, iy)

    @classmethod
    def compose_proper_name(cls, grid, p, anchor1: SemanticVector, anchor2: SemanticVector, role: str, title: str) -> ProperName:
        from translator import SemanticTranslator
        pres = grid.get_presence_column(p.x, p.y)
        act_idx = np.where(pres > 0.02)[0]
        cands = [grid.lexical_manifold[int(i)] for i in act_idx if grid.lexical_manifold[int(i)].category == LexicalCategory.CONTENT_OPEN and grid.lexical_manifold[int(i)].id not in p.tabooed_words]
        if len(cands) < 4:
            cands = list(grid.lexical_manifold[:min(30, len(grid.lexical_manifold))])
        w1 = min(cands, key=lambda w: w.vector.distance_to(anchor1))
        w2 = min([w for w in cands if w.id != w1.id] or cands, key=lambda w: w.vector.distance_to(anchor2))
        ph1, ph2 = p.lexicon_phonemes.get(w1.id, w1.phonemes), p.lexicon_phonemes.get(w2.id, w2.phonemes)
        h_val = float(grid.typology[p.y, p.x, 0])
        prof = LanguageProfile(name=f"Ono_{p.id}", head_directionality=h_val, synthesis_index=float(grid.typology[p.y, p.x, 1]), syllable_complexity=float(grid.typology[p.y, p.x, 2]))
        ph_fin = repair_phonemes((ph1[:3] + ph2[:3]) if h_val < 0.50 else (ph2[:3] + ph1[:3]), profile=prof, max_passes=2) or list(ph1)
        name_str = render_word_trajectory(np.stack([ph.vector for ph in ph_fin], axis=0), directional_bias=h_val)[0].replace("ˈ", "").capitalize()
        g1, g2 = SemanticTranslator.translate_vector_compositional(w1.vector), SemanticTranslator.translate_vector_compositional(w2.vector)
        gloss_str = f"{g1}-{g2}" if g1 != g2 else g1
        return ProperName(role=role, title=title, name=name_str, gloss=gloss_str, phonemes=ph_fin, epoch_coined=grid.epoch, origin_culture_id=p.id, etymology_log=[f"Ep {grid.epoch}: Coined '{name_str}' («{gloss_str}»)"])

    @classmethod
    def init_polity_onomastics(cls, grid, p) -> None:
        is_coastal = bool(np.any(grid.elev[max(0, p.y - 2) : p.y + 3, max(0, p.x - 2) : p.x + 3] <= 0.0))
        has_river = float(grid.discharge[p.y, p.x]) > 0.5
        ruler_title = (
            "Imperator" if "Imperial" in p.government_type
            else ("Doge" if ("Maritime" in p.government_type or "Republic" in p.government_type)
            else ("Hierophant" if "Sacred" in p.government_type else ("Khagan" if "Warband" in p.government_type else "Chieftain")))
        )
        p.ruler = cls.compose_proper_name(grid, p, SemanticSpace.PERSON, SemanticSpace.STONE if p.focuses.get("Civic", 0.5) >= p.focuses.get("Martial", 0.5) else SemanticSpace.FIRE, "ruler", ruler_title)
        p.pantheon = [
            cls.compose_proper_name(grid, p, SemanticSpace.SUN, SemanticSpace.FATHER, "deity", "Sky Sovereign"),
            cls.compose_proper_name(grid, p, SemanticSpace.WATER if (is_coastal or has_river) else SemanticSpace.EARTH, SemanticSpace.MOTHER, "deity", "Waters Mother" if (is_coastal or has_river) else "Hearth Mother"),
            cls.compose_proper_name(grid, p, SemanticSpace.FIRE, SemanticSpace.BEAST, "deity", "Storm Watcher"),
        ]
        if float(grid.elev[p.y, p.x]) > 0.35:
            p.creatures = [cls.compose_proper_name(grid, p, SemanticSpace.STONE, SemanticSpace.FIRE, "creature", "Alpine Wyrm")]
        elif is_coastal or has_river:
            p.creatures = [cls.compose_proper_name(grid, p, SemanticSpace.WATER, SemanticSpace.BEAST, "creature", "Tide Leviathan")]
        else:
            p.creatures = [cls.compose_proper_name(grid, p, SemanticSpace.TREE, SemanticSpace.MOON, "creature", "Grove Chimera")]

    @classmethod
    def coin_taboo_replacement(cls, grid, p, old_w: Word, reason: str) -> Word | None:
        if old_w.id in p.tabooed_words:
            return None
        from translator import SemanticTranslator

        prof_p = LanguageProfile(name=f"Taboo_{p.id}", head_directionality=float(grid.typology[p.y, p.x, 0]), synthesis_index=float(grid.typology[p.y, p.x, 1]), syllable_complexity=float(grid.typology[p.y, p.x, 2]))
        env_p = SimpleNamespace(altitude=float(grid.elev[p.y, p.x]), humidity=float(grid.hum[p.y, p.x]), temperature=float(grid.temp[p.y, p.x]), vegetation=float(grid.veg[p.y, p.x]), fauna=float(grid.fauna[p.y, p.x]), roughness=float(grid.roughness[p.y, p.x]), population=float(grid.pop[p.y, p.x]))
        act_idx = np.where(grid.get_presence_column(p.x, p.y) > 0.02)[0]
        local_pool = [grid.lexical_manifold[int(i)] for i in act_idx[:100]] or grid.lexical_manifold[:40]
        overlaid = grid._overlay_view(local_pool, p.x, p.y)
        ext_counts, ext_forms = inventory_counts(overlaid), {w.plain_form for w in overlaid}
        old_ph = p.lexicon_phonemes.get(old_w.id, old_w.phonemes)
        old_tensor = np.stack([ph.g for ph in old_ph], axis=0) if old_ph else old_w.tensor[:, :9]

        chosen_ph = None
        for _ in range(3):
            cand_ph = LexiconGenerator.generate_gestural_root(profile=prof_p, env=env_p, existing_words=overlaid, rng=grid.rng, existing_counts=ext_counts, existing_forms=ext_forms)
            if cand_ph and any(ph.is_vowel for ph in cand_ph) and trajectory_distance(np.stack([ph.g for ph in cand_ph], axis=0), old_tensor) >= 0.45:
                chosen_ph = cand_ph
                break
        if not chosen_ph:
            return None

        max_fam = max((w.derivation.root_family_id for w in grid.lexical_manifold), default=0) + 1
        old_gloss = SemanticTranslator.translate_vector_compositional(old_w.vector)
        old_form = render_word_trajectory(np.stack([ph.vector for ph in old_ph], axis=0))[0] if old_ph else old_w.form
        new_t = np.stack([ph.vector for ph in chosen_ph], axis=0)

        new_w = Word(
            vector=old_w.vector, phonemes=chosen_ph,
            derivation=DerivationRecord(root_family_id=max_fam, derivation_type=DerivationType.ROOT, local_parent_ids=(old_w.id,)),
            category=old_w.category, usage_frequency=max(1.3, float(old_w.usage_frequency)),
            generation_born=grid.epoch, origin_polity_id=p.id,
            history=[PhoneticHistoryEntry(epoch=grid.epoch, tensor=new_t, event=f"Taboo replacement for /{old_form}/ «{old_gloss}» ({reason})")],
        )
        grid.lexical_manifold.append(new_w)
        new_idx = len(grid.lexical_manifold) - 1
        p.lexicon_phonemes[new_w.id] = list(chosen_ph)
        p.lexicon_history[new_w.id] = [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in new_w.history]
        p.tabooed_words[old_w.id] = (new_w.id, reason)
        p._cached_inv_counts, p._cached_plain_forms = None, None

        d2 = (grid._grid_x - p.x) ** 2 + (grid._grid_y - p.y) ** 2
        heg_mask = np.clip(grid.hegemony[..., p.channel_idx] / 2.0, 0.15, 1.5)
        grid._wp_buf = GPUSemanticEngine.ensure_presence_capacity(grid._wp_buf, new_idx + 1)
        GPUSemanticEngine.set_presence_slice(grid._wp_buf, new_idx, (2.4 * heg_mask * np.exp(-d2 / 14.0)).astype(np.float32))
        grid._wp_dirty = True
        return new_w

    @classmethod
    def evolve_onomastics_and_toponyms(cls, grid) -> None:
        if not grid.polities:
            return
        p = grid.polities[grid.epoch % len(grid.polities)]
        if p.ruler is None:
            cls.init_polity_onomastics(grid, p)
        else:
            age_r = max(0, grid.epoch - p.ruler.epoch_coined)
            if grid.rng.random() < (1.0 - math.exp(-((age_r / 28.0) ** 2))):
                old_r = p.ruler
                cls.init_polity_onomastics(grid, p)
                new_r = p.ruler
                if new_r and old_r.phonemes and grid.rng.random() < 0.55:
                    prof_p = LanguageProfile(name=f"P_{p.id}", head_directionality=float(grid.typology[p.y, p.x, 0]), synthesis_index=float(grid.typology[p.y, p.x, 1]), syllable_complexity=float(grid.typology[p.y, p.x, 2]))
                    blend_ph = repair_phonemes(list(old_r.phonemes[:2]) + list(new_r.phonemes[-3:]), profile=prof_p, max_passes=2)
                    if blend_ph:
                        new_r.phonemes = blend_ph
                        new_r.name = render_word_trajectory(np.stack([ph.vector for ph in blend_ph], axis=0), directional_bias=prof_p.head_directionality)[0].replace("ˈ", "").capitalize()
                        new_r.etymology_log = [f"Ep {grid.epoch}: Succeeded {old_r.name} (dynastic root)"]
                if old_r.phonemes and p.lexicon_phonemes:
                    r_t = np.stack([ph.g for ph in old_r.phonemes], axis=0)
                    cands = [w for w in grid.lexical_manifold[:80] if w.id in p.lexicon_phonemes and w.id not in p.tabooed_words]
                    if cands:
                        closest = min(cands, key=lambda w: trajectory_distance(np.stack([ph.g for ph in p.lexicon_phonemes[w.id]], axis=0), r_t))
                        cls.coin_taboo_replacement(grid, p, closest, f"Death taboo for {old_r.title} {old_r.name}")

            if p.lexicon_phonemes:
                act_v, act_c = extract_active_inventory_idx(list(p.lexicon_phonemes.values())[:45])
                prof_p = LanguageProfile(name=f"P_{p.id}", head_directionality=float(grid.typology[p.y, p.x, 0]), synthesis_index=float(grid.typology[p.y, p.x, 1]), syllable_complexity=float(grid.typology[p.y, p.x, 2]))
                for entry in (p.pantheon + p.creatures):
                    if entry.phonemes and grid.rng.random() < 0.25:
                        old_n = entry.name
                        drifted = adapt_phonemes_to_inventory(entry.phonemes, act_v, act_c, prof_p, rng=grid.rng, fidelity_mean=0.92, fidelity_std=0.05)
                        if len(drifted) >= 4 and grid.rng.random() < 0.18:
                            drifted = drifted[:-1]
                        if drifted:
                            entry.phonemes = drifted
                            entry.name = render_word_trajectory(np.stack([ph.vector for ph in drifted], axis=0), directional_bias=prof_p.head_directionality)[0].replace("ˈ", "").capitalize()
                            if entry.name != old_n:
                                entry.etymology_log.append(f"Ep {grid.epoch}: Shifted '{old_n}' → '{entry.name}'")

        local_danger = float(np.mean(grid.danger_zones[max(0, p.y - 3) : p.y + 4, max(0, p.x - 3) : p.x + 4]))
        if len(grid.polities) > 1 and grid.rng.random() < (0.20 * (1.0 - p.tolerance + local_danger)):
            rival = min((o for o in grid.polities if o.id != p.id), key=lambda o: math.hypot(o.x - p.x, o.y - p.y))
            p.rival_polity_id = rival.id
            shared = [w for w in grid.lexical_manifold[:90] if w.id in p.lexicon_phonemes and w.id in rival.lexicon_phonemes and w.id not in p.tabooed_words]
            if shared:
                cls.coin_taboo_replacement(grid, p, shared[int(grid.rng.integers(len(shared)))], f"Anti-shibboleth vs {rival.name or f'Polity #{rival.id}'}")

        lms = list(grid.landmarks.values())
        if lms:
            for lm in [lms[(grid.epoch * 4 + k) % len(lms)] for k in range(min(4, len(lms)))]:
                if not lm.phonemes or grid.rng.random() > 0.28:
                    continue
                owner = next((pol for pol in grid.polities if pol.id == lm.source_culture_id), None)
                if not owner or not owner.lexicon_phonemes:
                    continue
                ix, iy = int(np.clip(round(lm.x), 0, grid.W - 1)), int(np.clip(round(lm.y), 0, grid.H - 1))
                act_v, act_c = extract_active_inventory_idx(list(owner.lexicon_phonemes.values())[:45])
                prof_l = LanguageProfile(name=f"L_{lm.id}", head_directionality=float(grid.typology[iy, ix, 0]), synthesis_index=float(grid.typology[iy, ix, 1]), syllable_complexity=float(grid.typology[iy, ix, 2]))
                old_n = lm.name_endonym
                drifted = adapt_phonemes_to_inventory(lm.phonemes, act_v, act_c, prof_l, rng=grid.rng, fidelity_mean=0.93, fidelity_std=0.04)
                if len(drifted) >= 4 and grid.rng.random() < 0.15:
                    drifted = drifted[:-1]
                if drifted:
                    lm.phonemes = drifted
                    lm.name_endonym = render_word_trajectory(np.stack([ph.vector for ph in drifted], axis=0), directional_bias=prof_l.head_directionality)[0].replace("ˈ", "").capitalize()
                    if lm.name_endonym != old_n:
                        lm.etymology_log.append(f"Ep {grid.epoch}: Eroded '{old_n}' → '{lm.name_endonym}'")