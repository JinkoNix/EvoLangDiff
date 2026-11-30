"""
world_grid.py — Core Simulation Orchestrator:
Polities, Geodesic Reaction-Diffusion Hegemony, Active Diplomatic Contracts,
Food Redistribution, Tech Spillover, Word-Presence Diffusion & Taboo Divergence.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Sequence
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from geography import (
    GeographyEngine,
    Lake,
    conservative_advection_divergence_2d,
    conservative_flux_divergence_2d,
    diffuse_masked_2d,
    laplacian_isotropic_2d,
)
from gpu_accelerator import GPUSemanticEngine
from language import LanguageProfile, inventory_counts, sound_change_step
from lexicon import LexiconGenerator
from onomastics import Landmark, OnomasticsEngine, ProperName
from phonetics import render_word_trajectory, trajectory_distance
from word import Phoneme, PhoneticHistoryEntry, Word


@dataclass
class Polity:
    id: int
    name: str
    literal_meaning: str
    x: int
    y: int
    prestige: float
    color: list[int]
    age: int
    dist_cells: np.ndarray
    semantic_vector: list[float]
    fx: float = 0.0
    fy: float = 0.0
    channel_idx: int = 0
    government_type: str = "Nomadic Clan"
    centralization: float = 0.35
    infrastructure_bias: float = 0.30
    sacred_focus: float = 0.45
    tolerance: float = 0.60
    external_threat: float = 0.0
    focuses: dict[str, float] = field(default_factory=dict)
    dominant_focus: str = "Pastoral"
    militia_power: float = 1.0
    scarcity_pressure: float = 0.0
    is_standardized: bool = False
    standard_epoch: int = 0
    standard_tier: int = 0
    ruler: ProperName | None = None
    pantheon: list[ProperName] = field(default_factory=list)
    creatures: list[ProperName] = field(default_factory=list)
    canonical_roots: dict[int, list[Phoneme]] = field(default_factory=dict)
    classical_roots: dict[int, list[Phoneme]] = field(default_factory=dict)
    lexicon_phonemes: dict[int, list[Phoneme]] = field(default_factory=dict)
    lexicon_history: dict[int, list[PhoneticHistoryEntry]] = field(default_factory=dict)
    is_decapitated: bool = False
    last_secession_epoch: int = 0
    tabooed_words: dict[int, tuple[int, str]] = field(default_factory=dict)
    rival_polity_id: int | None = None
    geo_dist_cells: np.ndarray | None = field(default=None, repr=False)
    _cached_inv_counts: np.ndarray | None = field(default=None, repr=False)
    _cached_plain_forms: set[str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.fx == 0.0 and self.x != 0:
            self.fx = float(self.x)
        if self.fy == 0.0 and self.y != 0:
            self.fy = float(self.y)


@dataclass
class Contract:
    kind: str  # "War", "Tributary Vassalage", "Trade Pact", "Defensive Alliance", "Border Truce"
    party_a: int
    party_b: int
    epoch_signed: int
    duration: int = 24
    terms: str = ""

    def to_dict(self, names: dict[int, str], epoch: int | None = None) -> dict:
        d = {
            "kind": self.kind,
            "party_a": self.party_a,
            "party_b": self.party_b,
            "party_a_name": names.get(self.party_a, f"Polity #{self.party_a}"),
            "party_b_name": names.get(self.party_b, f"Polity #{self.party_b}"),
            "epoch_signed": self.epoch_signed,
            "duration": self.duration,
            "terms": self.terms,
        }
        if epoch is not None:
            d["remaining"] = max(0, self.duration - (epoch - self.epoch_signed))
        return d


class WorldGrid:
    MAX_POLITIES = 128

    def __init__(self, size: int = 64, seed: int = 42, proto_roots: Sequence[Word] | None = None, num_hearths: int = 1):
        self.H, self.W = size, size
        self.epoch = 0
        self.rng = np.random.default_rng(seed)
        self.wind = np.array([0.80, -0.25], dtype=np.float32)
        self.wind /= np.linalg.norm(self.wind)

        self.Y_grid, self.X_grid = np.meshgrid(
            np.linspace(0.0, 1.0, self.H, dtype=np.float32),
            np.linspace(0.0, 1.0, self.W, dtype=np.float32),
            indexing='ij',
        )

        self.elev = np.zeros((self.H, self.W), dtype=np.float32)
        self.slope = np.zeros((self.H, self.W), dtype=np.float32)
        self.roughness = np.zeros((self.H, self.W), dtype=np.float32)
        self.temp = np.zeros((self.H, self.W), dtype=np.float32)
        self.hum = np.zeros((self.H, self.W), dtype=np.float32)
        self.veg = np.zeros((self.H, self.W), dtype=np.float32)
        self.fauna = np.zeros((self.H, self.W), dtype=np.float32)
        self.cropland = np.zeros((self.H, self.W), dtype=np.float32)
        self.herds = np.zeros((self.H, self.W), dtype=np.float32)
        self.soil_health = np.ones((self.H, self.W), dtype=np.float32)
        self.scarcity = np.zeros((self.H, self.W), dtype=np.float32)

        self.base_capacity = np.zeros((self.H, self.W), dtype=np.float32)
        self.capacity = np.zeros((self.H, self.W), dtype=np.float32)
        self.resource_value = np.zeros((self.H, self.W), dtype=np.float32)
        self.discharge = np.zeros((self.H, self.W), dtype=np.float32)
        self.river_paths: list[list[list[float]]] = []
        self.lakes: list[Lake] = []

        self.pop = np.zeros((self.H, self.W), dtype=np.float32)
        self.migration_vx = np.zeros((self.H, self.W), dtype=np.float32)
        self.migration_vy = np.zeros((self.H, self.W), dtype=np.float32)
        self.infrastructure = np.zeros((self.H, self.W), dtype=np.float32)
        self.prestige = np.zeros((self.H, self.W), dtype=np.float32)

        self.attention = np.full((self.H, self.W, 7), 1.0, dtype=np.float32)
        self.typology = np.full((self.H, self.W, 3), 0.50, dtype=np.float32)
        self.permeability = np.ones((self.H, self.W), dtype=np.float32)
        self.border_barrier = np.zeros((self.H, self.W), dtype=np.float32)
        self.danger_zones = np.zeros((self.H, self.W), dtype=np.float32)
        self.phonetic_bias = np.zeros((self.H, self.W, 9), dtype=np.float32)
        self.phonetic_drift_field = np.zeros((self.H, self.W, 9), dtype=np.float32)

        self.hegemony = np.zeros((self.H, self.W, 16), dtype=np.float32)
        self._free_channels: list[int] = list(range(15, -1, -1))
        self.polities: list[Polity] = []
        self.contracts: list[Contract] = []
        self.landmarks: dict[int, Landmark] = {}
        self.next_landmark_id = 1
        self.next_polity_id = 0
        self.new_city_events: list[dict] = []
        self.events: list[str] = []
        self._probe_cache: dict[tuple[float, float, int], dict] = {}
        self._probe_words_cache: dict[tuple[float, float, int], dict[int, Word]] = {}
        self._phono_cursor = 0
        self._drift_cursor = 0
        self.phonology_steps = 2
        self.phonology_cohort = 200

        self._grid_y, self._grid_x = np.indices((self.H, self.W), dtype=np.float32)
        self.lexical_manifold: list[Word] = [w.copy() for w in proto_roots] if proto_roots else []
        self._hearth_word_indices: dict[int, list[int]] = {}
        self._wp_buf = GPUSemanticEngine.alloc_presence_buffer(max(256, len(self.lexical_manifold)), self.H, self.W)
        self._wp_cpu_cache: np.ndarray | None = None
        self._wp_dirty = True
        self._elev_version = 1
        self._terrain_cache: dict[str, Any] = {}

        GeographyEngine.init_geography(self)
        GeographyEngine.init_hydrology(self)
        self._init_demographics(use_shared_proto=bool(proto_roots), num_hearths=num_hearths)
        self._init_word_presence()
        self._update_geodesic_distances()

    @staticmethod
    def _bilerp(arr: np.ndarray, x: float, y: float):
        H, W = arr.shape[:2]
        xf = float(np.clip(x, 0.0, W - 1.0))
        yf = float(np.clip(y, 0.0, H - 1.0))
        x0, y0 = int(math.floor(xf)), int(math.floor(yf))
        x1, y1 = min(W - 1, x0 + 1), min(H - 1, y0 + 1)
        fx, fy = xf - x0, yf - y0
        return (
            arr[y0, x0] * ((1.0 - fx) * (1.0 - fy))
            + arr[y0, x1] * (fx * (1.0 - fy))
            + arr[y1, x0] * ((1.0 - fx) * fy)
            + arr[y1, x1] * (fx * fy)
        )

    def _alloc_channel(self) -> int:
        if not self._free_channels:
            old_c = self.hegemony.shape[-1]
            self.hegemony = np.pad(self.hegemony, ((0, 0), (0, 0), (0, 8)), mode='constant')
            self._free_channels.extend(range(old_c + 7, old_c - 1, -1))
        ch = self._free_channels.pop()
        self.hegemony[..., ch] = 0.0
        return ch

    def _free_channel(self, ch: int) -> None:
        if 0 <= ch < self.hegemony.shape[-1]:
            self.hegemony[..., ch] = 0.0
            if ch not in self._free_channels:
                self._free_channels.append(ch)

    def _channel_to_polity(self) -> dict[int, Polity]:
        return {p.channel_idx: p for p in self.polities}

    def _ensure_terrain_cache(self) -> dict[str, Any]:
        return GeographyEngine.ensure_terrain_cache(self)

    def evaluate_site_semantic_vector(self, x: float, y: float) -> list[float]:
        return GeographyEngine.evaluate_site_semantic_vector(self, x, y)

    @property
    def word_presence(self) -> np.ndarray:
        n = max(1, len(self.lexical_manifold))
        if self._wp_dirty or self._wp_cpu_cache is None or self._wp_cpu_cache.shape[0] < n:
            buf = self._wp_buf
            self._wp_cpu_cache = buf[:n].detach().cpu().numpy() if hasattr(buf, "detach") else buf[:n].copy()
            self._wp_dirty = False
        return self._wp_cpu_cache

    @word_presence.setter
    def word_presence(self, arr: np.ndarray) -> None:
        self._wp_buf = GPUSemanticEngine.ensure_presence_capacity(self._wp_buf, arr.shape[0])
        for i in range(arr.shape[0]):
            GPUSemanticEngine.set_presence_slice(self._wp_buf, i, arr[i])
        self._wp_dirty = True

    def get_presence_column(self, x: int, y: int) -> np.ndarray:
        return GPUSemanticEngine.get_presence_column(self._wp_buf, len(self.lexical_manifold), x, y)

    def get_presence_column_interp(self, x: float, y: float) -> np.ndarray:
        return GPUSemanticEngine.get_presence_column_interp(self._wp_buf, len(self.lexical_manifold), x, y)

    def assign_polity_chroma(self, polity_id: int) -> list[int]:
        hue = (0.08 + polity_id * 0.618033988749895) % 1.0
        r_f, g_f, b_f = colorsys.hls_to_rgb(hue, 0.54, 0.85)
        return [int(r_f * 255), int(g_f * 255), int(b_f * 255)]

    def _assign_polity_name(self, p: Polity) -> None:
        if p.ruler and p.ruler.name:
            p.name = f"{p.government_type} of {p.ruler.name}"
            p.literal_meaning = f"Seat of {p.ruler.title} {p.ruler.name} ({p.ruler.gloss})"
        else:
            p.name = f"{p.government_type} #{p.id}"
            p.literal_meaning = "Autonomous Territory"

    def _update_geodesic_distances(self) -> None:
        if not self.polities:
            return
        H, W = self.H, self.W
        n_nodes = H * W
        water_pen = np.where(self.elev <= 0.0, 4.5 + 14.0 * np.maximum(0.0, -self.elev), 0.0)
        cell_cost = (
            (1.0 + 3.8 * self.slope + 1.8 * self.border_barrier + water_pen)
            / (1.0 + 0.25 * np.log1p(self.infrastructure))
        ).astype(np.float32)

        rows_l, cols_l, vals_l = [], [], []
        idx_grid = np.arange(n_nodes, dtype=np.int32).reshape(H, W)
        for dy, dx, step_len in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
            y0, y1 = max(0, -dy), min(H, H - dy)
            x0, x1 = max(0, -dx), min(W, W - dx)
            u = idx_grid[y0:y1, x0:x1].ravel()
            v = idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx].ravel()
            w = (0.5 * step_len * (cell_cost[y0:y1, x0:x1] + cell_cost[y0 + dy : y1 + dy, x0 + dx : x1 + dx])).ravel()
            rows_l.extend((u, v))
            cols_l.extend((v, u))
            vals_l.extend((w, w))

        graph = csr_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(n_nodes, n_nodes),
        )
        sources = [int(np.clip(p.y, 0, H - 1)) * W + int(np.clip(p.x, 0, W - 1)) for p in self.polities]
        dist_mat = dijkstra(graph, directed=False, indices=sources)
        if dist_mat.ndim == 1:
            dist_mat = dist_mat[np.newaxis, :]
        for i, p in enumerate(self.polities):
            p.geo_dist_cells = dist_mat[i].reshape(H, W).astype(np.float32)

    def _compute_caloric_balance(self):
        C_m, A_b, S_c = self.attention[..., 0], self.attention[..., 1], self.attention[..., 5]
        yield_agri = (1.6 * self.veg + 4.4 * self.cropland + 2.8 * np.tanh(self.discharge)) * (0.6 + 0.4 * C_m / 1.5) * (0.6 + 0.4 * S_c / 1.5) * np.maximum(0.2, self.temp)
        yield_pastoral = (1.5 * self.fauna + 2.2 * self.herds + 0.8 * self.veg) * (0.6 + 0.4 * A_b / 1.5)
        caloric_yield = np.maximum(0.10, yield_agri + yield_pastoral - np.maximum(0.0, 0.20 - self.temp) * 3.5 * np.maximum(0.0, 1.0 - C_m / 1.2)) * (1.0 + 0.65 * np.log1p(self.infrastructure))
        caloric_demand = self.pop * 0.98
        net_cal = caloric_yield - caloric_demand
        return caloric_yield, caloric_demand, net_cal

    def _update_polity_focuses_and_governance(self, p: Polity, dom_mask: np.ndarray | None = None) -> None:
        px, py = p.x, p.y
        attn = self.attention[py, px]
        infra_cap, pop_cap = float(self.infrastructure[py, px]), float(self.pop[py, px])
        fauna_cap = float(self.fauna[py, px] + self.herds[py, px])
        local_danger = float(np.mean(self.danger_zones[max(0, py - 2) : py + 3, max(0, px - 2) : px + 3]))
        is_coastal = bool(np.any(self.elev[max(0, py - 2) : py + 3, max(0, px - 2) : px + 3] <= 0.0))
        has_river = float(self.discharge[py, px]) > 0.5

        if dom_mask is not None and np.any(dom_mask):
            mean_scarcity, total_pop_dom = float(np.mean(self.scarcity[dom_mask])), float(np.sum(self.pop[dom_mask]))
        else:
            mean_scarcity, total_pop_dom = float(self.scarcity[py, px]), pop_cap
        p.scarcity_pressure = 0.80 * p.scarcity_pressure + 0.20 * mean_scarcity

        max_threat = 0.0
        war_enemies = {
            (c.party_b if c.party_a == p.id else c.party_a)
            for c in self.contracts if c.kind == "War" and (c.party_a == p.id or c.party_b == p.id)
        }
        for o in self.polities:
            if o.id == p.id:
                continue
            d_o = math.hypot(o.x - px, o.y - py)
            if d_o > 18.0:
                continue
            is_hostile = (o.id in war_enemies) or (o.id == p.rival_polity_id) or (o.focuses.get("Martial", 0.3) > 0.52 and o.militia_power > p.militia_power * 0.85)
            if is_hostile:
                t_val = (o.militia_power / max(0.5, p.militia_power)) * (0.4 + o.focuses.get("Martial", 0.4)) * math.exp(-d_o / 7.5)
                if t_val > max_threat:
                    max_threat = t_val
        p.external_threat = 0.75 * p.external_threat + 0.25 * math.tanh(max_threat * 0.55)

        crowding = max(0.0, float(self.pop[py, px] / max(0.35, self.capacity[py, px])) - 0.60)
        raw_focuses = {
            "Martial": math.tanh(
                0.28 * float(attn[3]) + 0.85 * p.scarcity_pressure + 0.50 * crowding
                + 0.60 * local_danger + 0.75 * p.external_threat + 0.12 * max(0.0, float(self.elev[py, px]))
            ),
            "Civic": math.tanh(
                0.24 * float(attn[5]) + 0.20 * float(attn[0]) + 0.18 * math.log1p(infra_cap)
                + 0.10 * math.log1p(pop_cap) - 0.18 * p.scarcity_pressure
            ),
            "Mercantile": math.tanh(
                0.34 * float(attn[6]) + 0.24 * float(attn[4])
                + (0.28 if is_coastal else 0.0) + (0.18 if has_river else 0.0) + 0.10 * math.log1p(infra_cap)
            ),
            "Ritual": math.tanh(
                0.38 * float(attn[2]) + 0.22 * float(attn[3]) + 0.12 * math.log1p(max(0, self.epoch - p.age) * 0.1) + 0.15 * p.scarcity_pressure
            ),
            "Pastoral": math.tanh(
                0.38 * float(attn[1]) + 0.28 * fauna_cap * 0.45 + 0.28 * math.exp(-infra_cap * 0.25)
            ),
        }
        p.focuses = dict(raw_focuses) if not p.focuses else {k: 0.85 * p.focuses.get(k, val) + 0.15 * val for k, val in raw_focuses.items()}
        p.dominant_focus = max(p.focuses, key=lambda k: p.focuses[k])

        target_cent = float(np.clip(0.16 + 0.60 * math.tanh(0.22 * math.log1p(infra_cap) + 0.28 * p.focuses["Civic"] + 0.18 * p.focuses["Martial"]) + 0.14 * p.standard_tier, 0.15, 0.98))
        p.centralization = 0.90 * p.centralization + 0.10 * target_cent
        p.infrastructure_bias = 0.90 * p.infrastructure_bias + 0.10 * float(np.clip(0.20 + 0.70 * p.focuses["Civic"], 0.1, 0.95))
        p.sacred_focus = 0.90 * p.sacred_focus + 0.10 * float(np.clip(0.20 + 0.70 * p.focuses["Ritual"], 0.1, 0.95))
        p.tolerance = 0.90 * p.tolerance + 0.10 * float(np.clip(0.25 + 0.55 * p.focuses["Mercantile"] - 0.30 * p.scarcity_pressure - 0.25 * local_danger - 0.20 * p.external_threat, 0.1, 0.95))
        p.militia_power = float(
            (max(0.1, total_pop_dom) ** 0.68)
            * (0.30 + 0.95 * p.focuses["Martial"])
            * (1.0 + 1.25 * p.scarcity_pressure + 0.70 * p.external_threat)
            * (1.0 + 0.28 * math.log1p(infra_cap))
        )

        dom = p.dominant_focus
        if p.standard_tier >= 2:
            p.government_type = "Thalassocratic Empire" if (dom == "Mercantile" and is_coastal) else ("Imperial Khanate" if dom == "Martial" else ("Sacred Imperium" if dom == "Ritual" else "Imperial Hegemony"))
        elif infra_cap >= 2.2 or p.centralization >= 0.48:
            p.government_type = {"Civic": "Civic Republic", "Martial": "Fortified Principality", "Mercantile": "Maritime League" if is_coastal else "Trade Commonwealth", "Ritual": "Sacred Synod", "Pastoral": "Agrarian Kingdom"}.get(dom, "Settled Domain")
        else:
            p.government_type = {"Civic": "Settled Chiefdom", "Martial": "Warband Confederacy", "Mercantile": "Coastal Traders" if is_coastal else "Caravan League", "Ritual": "Sacred Clan", "Pastoral": "Nomadic Clan"}.get(dom, "Nomadic Clan")

    def _select_focus_canonical_roots(self, p: Polity, limit: int = 80) -> dict[int, list[Phoneme]]:
        f = p.focuses or {}
        m, c_f, me, r, pa = f.get("Martial", 0.5), f.get("Civic", 0.5), f.get("Mercantile", 0.5), f.get("Ritual", 0.5), f.get("Pastoral", 0.5)
        def _aff(w: Word) -> float:
            c, a, v, pot, dyn, soc, ext = w.vector.coords
            return m*(0.6*pot+0.4*dyn) + c_f*(0.65*soc+0.35*c) + me*(0.55*ext+0.45*dyn) + r*(0.55*v+0.45*soc) + pa*(0.55*a+0.45*c) + 0.15*float(w.usage_frequency)
        return {w.id: [ph.drift() for ph in p.lexicon_phonemes.get(w.id, w.phonemes)] for w in sorted(self.lexical_manifold, key=_aff, reverse=True)[:limit]}

    def _spawn_clan(self, sx: int, sy: int, footprint: np.ndarray, name_hint: str = "") -> None:
        nid = self.next_polity_id
        self.next_polity_id += 1
        ch = self._alloc_channel()
        dist = np.hypot(self._grid_x - sx, self._grid_y - sy)
        iso_fp = (2.0 * np.exp(-(dist ** 2) / 10.0)).astype(np.float32)

        nearest_p = min(self.polities, key=lambda pol: math.hypot(pol.x - sx, pol.y - sy)) if self.polities else None
        inherited_phon, inherited_hist, inherited_taboos = {}, {}, {}

        if nearest_p and nearest_p.lexicon_phonemes:
            inherited_phon = {wid: [ph.drift() for ph in plist] for wid, plist in nearest_p.lexicon_phonemes.items()}
            inherited_hist = {wid: [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in hlist] for wid, hlist in nearest_p.lexicon_history.items()}
            inherited_taboos = dict(nearest_p.tabooed_words)
            clan_type = "Branch Tribe"
        else:
            iso_rng = np.random.default_rng(int(self.rng.integers(100000)) + nid * 331)
            iso_env = SimpleNamespace(altitude=float(self.elev[sy, sx]), humidity=float(self.hum[sy, sx]), temperature=float(self.temp[sy, sx]), vegetation=float(self.veg[sy, sx]), fauna=float(self.fauna[sy, sx]), roughness=float(self.roughness[sy, sx]), population=float(self.pop[sy, sx]))
            for w in LexiconGenerator.populate_proto_lexicon(population=float(self.pop[sy, sx]), env=iso_env, rng=iso_rng):
                w.origin_polity_id, w.generation_born, w.derivation.root_family_id = nid, self.epoch, w.id
                if w.history:
                    w.history[0] = PhoneticHistoryEntry(epoch=self.epoch, tensor=w.tensor.copy(), event=f"Isolate Root (#{nid})")
                self.lexical_manifold.append(w)
                inherited_phon[w.id] = list(w.phonemes)
                inherited_hist[w.id] = [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in w.history]
                new_idx = len(self.lexical_manifold) - 1
                self._wp_buf = GPUSemanticEngine.ensure_presence_capacity(self._wp_buf, new_idx + 1)
                GPUSemanticEngine.set_presence_slice(self._wp_buf, new_idx, iso_fp)
                self._wp_dirty = True
            clan_type = "Indigenous Isolate"

        pol_new = Polity(
            id=nid, name=name_hint, literal_meaning="",
            x=int(sx), y=int(sy), fx=float(sx), fy=float(sy),
            prestige=1.2, color=self.assign_polity_chroma(nid),
            age=self.epoch, dist_cells=dist, semantic_vector=self.evaluate_site_semantic_vector(float(sx), float(sy)),
            channel_idx=ch, government_type="Nomadic Clan", centralization=0.30,
            infrastructure_bias=0.25, sacred_focus=0.45, tolerance=0.65,
            lexicon_phonemes=inherited_phon, lexicon_history=inherited_hist, tabooed_words=inherited_taboos,
        )
        self._update_polity_focuses_and_governance(pol_new)
        OnomasticsEngine.init_polity_onomastics(self, pol_new)
        if not name_hint:
            self._assign_polity_name(pol_new)
        self.polities.append(pol_new)
        self.hegemony[..., ch] = np.where(footprint, 5.0 * np.exp(-dist ** 2 / 6.0), 0.0)

        if nearest_p and nearest_p.lexicon_phonemes:
            cand_w = [w for w in self.lexical_manifold[:60] if w.id in pol_new.lexicon_phonemes and w.id not in pol_new.tabooed_words]
            if cand_w:
                for ow in self.rng.choice(cand_w, size=min(2, len(cand_w)), replace=False):
                    OnomasticsEngine.coin_taboo_replacement(self, pol_new, ow, f"Diverged from {nearest_p.name or f'Polity #{nearest_p.id}'}")

        self.events.append(f"Epoch {self.epoch}: Settlers branched as {pol_new.name} ({clan_type}) at ({sx}, {sy}).")

    def _seed_unclaimed_clans(self, k_max: int = 5) -> None:
        land = self.elev > 0.0
        tot_h = self.hegemony.sum(axis=-1)
        free = land & (self.pop > 0.18) & (tot_h < 0.55)
        for _ in range(k_max):
            if len(self.polities) >= self.MAX_POLITIES:
                break
            if self.polities:
                d_caps = np.min(np.stack([p.dist_cells for p in self.polities], axis=-1), axis=-1)
                d_eff = d_caps / (0.35 + 0.65 * self.permeability)
                d_mask = (d_caps >= 1.8) & (d_eff >= 4.0)
            else:
                d_eff = np.full(land.shape, 1e3, dtype=np.float32)
                d_mask = land
            score = np.where(free & d_mask, self.pop * np.minimum(d_eff, 16.0), -1.0)
            sy, sx = np.unravel_index(np.argmax(score), score.shape)
            if score[sy, sx] <= 0.0:
                break
            footprint = land & (np.hypot(self._grid_x - sx, self._grid_y - sy) < 3.5)
            clear_r = np.hypot(self._grid_x - sx, self._grid_y - sy) < 2.0
            self.hegemony[clear_r] *= 0.15
            self._spawn_clan(int(sx), int(sy), footprint)

    def _init_demographics(self, use_shared_proto: bool = False, num_hearths: int = 1) -> None:
        fertility = np.where(self.elev > 0.10, self.capacity * self.veg, -1.0)
        sorted_indices = np.argsort(fertility.ravel())[::-1]
        hearth_nodes: list[tuple[int, int]] = []
        for idx in sorted_indices:
            cy, cx = np.unravel_index(idx, fertility.shape)
            if not any(math.hypot(cx - hx, cy - hy) < 12.0 for hy, hx in hearth_nodes):
                hearth_nodes.append((int(cy), int(cx)))
                if len(hearth_nodes) >= num_hearths:
                    break

        self.polities, self._hearth_word_indices = [], {}
        if not use_shared_proto:
            self.lexical_manifold = []

        for pid, (cy, cx) in enumerate(hearth_nodes):
            dy, dx = self.Y_grid - self.Y_grid[cy, cx], self.X_grid - self.X_grid[cy, cx]
            self.pop += (1.35 * np.exp(-(dx ** 2 + dy ** 2) / 0.0055)).astype(np.float32)
            self.infrastructure = np.maximum(self.infrastructure, (0.90 * np.exp(-((self._grid_x - cx) ** 2 + (self._grid_y - cy) ** 2) / 1.8)).astype(np.float32))

            is_high, is_riv = self.elev[cy, cx] > 0.40, self.discharge[cy, cx] > 1.2
            self.typology[cy, cx, 0] = 0.18 if is_high else (0.80 if self.elev[cy, cx] < 0.08 else 0.50)
            self.typology[cy, cx, 1] = 0.70 if is_high else (0.35 if is_riv else 0.50)
            self.typology[cy, cx, 2] = 0.75 if is_high else (0.30 if self.elev[cy, cx] < 0.08 else 0.50)

            hearth_env = SimpleNamespace(altitude=float(self.elev[cy, cx]), humidity=float(self.hum[cy, cx]), temperature=float(self.temp[cy, cx]), vegetation=float(self.veg[cy, cx]), fauna=float(self.fauna[cy, cx]), roughness=float(self.roughness[cy, cx]), population=float(self.pop[cy, cx]))
            if use_shared_proto:
                lex_phon = {w.id: [p.drift() for p in w.phonemes] for w in self.lexical_manifold}
                lex_hist = {w.id: [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in w.history] for w in self.lexical_manifold}
            else:
                hearth_rng = np.random.default_rng(int(self.rng.integers(100000)) + pid * 997)
                family_words = LexiconGenerator.populate_proto_lexicon(population=float(self.pop[cy, cx]), env=hearth_env, rng=hearth_rng)
                h_indices = []
                for w in family_words:
                    w.origin_polity_id, w.derivation.root_family_id = pid, w.id
                    if w.history:
                        w.history[0] = PhoneticHistoryEntry(epoch=0, tensor=w.tensor.copy(), event=f"Proto-Root (Cradle #{pid})")
                    self.lexical_manifold.append(w)
                    h_indices.append(len(self.lexical_manifold) - 1)
                self._hearth_word_indices[pid] = h_indices
                lex_phon = {w.id: list(w.phonemes) for w in family_words}
                lex_hist = {w.id: [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in w.history] for w in family_words}

            ch = self._alloc_channel()
            env_label = "Valley Cradle" if is_riv else ("Upland Cradle" if is_high else "Coastal Cradle")
            pol_h = Polity(
                id=pid, name=f"Cradle #{pid} ({env_label})", literal_meaning=f"Original {env_label}",
                x=int(cx), y=int(cy), fx=float(cx), fy=float(cy),
                prestige=1.4, color=self.assign_polity_chroma(pid),
                age=0, dist_cells=np.sqrt((self._grid_x - cx) ** 2 + (self._grid_y - cy) ** 2),
                semantic_vector=self.evaluate_site_semantic_vector(float(cx), float(cy)),
                channel_idx=ch, government_type="Nomadic Clan", centralization=0.30,
                infrastructure_bias=0.25, sacred_focus=0.45, tolerance=0.65,
                lexicon_phonemes=lex_phon, lexicon_history=lex_hist,
            )
            self._update_polity_focuses_and_governance(pol_h)
            OnomasticsEngine.init_polity_onomastics(self, pol_h)
            self.polities.append(pol_h)
            self.hegemony[cy, cx, ch] = 4.5

        self.next_polity_id = len(hearth_nodes)
        OnomasticsEngine.discover_and_update_landmarks(self)

    def _step_diplomatic_contracts(self) -> None:
        active_ids = {p.id for p in self.polities}
        name_map = {p.id: (p.name or f"Polity #{p.id}") for p in self.polities}

        kept_contracts: list[Contract] = []
        new_truces: list[Contract] = []
        for c in self.contracts:
            if c.party_a not in active_ids or c.party_b not in active_ids:
                continue
            if (self.epoch - c.epoch_signed) < c.duration:
                kept_contracts.append(c)
            elif c.kind == "War":
                truce = Contract(
                    "Border Truce", c.party_a, c.party_b, self.epoch,
                    duration=14, terms="Post-war armistice & border freeze",
                )
                new_truces.append(truce)
                self.events.append(
                    f"Epoch {self.epoch}: {name_map[c.party_a]} & {name_map[c.party_b]} signed a Border Truce."
                )

        self.contracts = kept_contracts + new_truces
        existing_pairs = {(min(c.party_a, c.party_b), max(c.party_a, c.party_b)): c for c in self.contracts}

        for i, pa in enumerate(self.polities):
            for pb in self.polities[i + 1 :]:
                d_ab = math.hypot(pa.x - pb.x, pa.y - pb.y)
                if d_ab > 16.0:
                    continue
                pair = (min(pa.id, pb.id), max(pa.id, pb.id))
                if pair in existing_pairs:
                    continue

                m_diff = float(np.linalg.norm(self.attention[pa.y, pa.x] - self.attention[pb.y, pb.x])) / 2.5
                p_war = math.tanh(
                    0.45 * (pa.scarcity_pressure + pb.scarcity_pressure)
                    + 0.42 * (pa.focuses.get("Martial", 0.3) + pb.focuses.get("Martial", 0.3))
                    + 0.35 * m_diff - 0.35 * min(pa.tolerance, pb.tolerance)
                )
                power_ratio = max(pa.militia_power, pb.militia_power) / (min(pa.militia_power, pb.militia_power) + 0.2)

                if power_ratio > 2.0 and max(pa.centralization, pb.centralization) > 0.40 and self.rng.random() < 0.16:
                    suz, vas = (pa, pb) if pa.militia_power >= pb.militia_power else (pb, pa)
                    self.contracts.append(Contract("Tributary Vassalage", suz.id, vas.id, self.epoch, duration=32, terms="Prestige tribute & superstrate fealty"))
                    self.events.append(f"Epoch {self.epoch}: {name_map[vas.id]} swore Tributary Vassalage to {name_map[suz.id]}.")
                elif self.rng.random() < (0.20 * p_war):
                    agg, dfd = (pa, pb) if (pa.scarcity_pressure + pa.focuses.get("Martial", 0.3)) >= (pb.scarcity_pressure + pb.focuses.get("Martial", 0.3)) else (pb, pa)
                    agg.rival_polity_id, dfd.rival_polity_id = dfd.id, agg.id
                    self.contracts.append(Contract("War", agg.id, dfd.id, self.epoch, duration=18, terms="Resource & territorial conquest"))
                    self.events.append(f"Epoch {self.epoch}: {name_map[agg.id]} declared War on {name_map[dfd.id]}!")
                elif pa.external_threat > 0.35 and pb.external_threat > 0.35 and m_diff < 0.80 and self.rng.random() < 0.20:
                    self.contracts.append(Contract("Defensive Alliance", pa.id, pb.id, self.epoch, duration=28, terms="Mutual militia defense vs aggressors"))
                    self.events.append(f"Epoch {self.epoch}: {name_map[pa.id]} & {name_map[pb.id]} formed a Defensive Alliance.")
                elif (pa.focuses.get("Mercantile", 0.4) + pb.focuses.get("Mercantile", 0.4)) > 1.00 and min(pa.tolerance, pb.tolerance) > 0.32 and self.rng.random() < 0.18:
                    self.contracts.append(Contract("Trade Pact", pa.id, pb.id, self.epoch, duration=30, terms="Open river/sea corridors & loan exchange"))
                    self.events.append(f"Epoch {self.epoch}: {name_map[pa.id]} & {name_map[pb.id]} ratified a Trade Pact.")

    def _init_word_presence(self) -> None:
        if not self.polities or not self.lexical_manifold:
            return
        n_total = len(self.lexical_manifold)
        self._wp_buf = GPUSemanticEngine.ensure_presence_capacity(self._wp_buf, n_total + 64)
        if self._hearth_word_indices:
            for p in self.polities:
                local_fp = (2.2 * np.exp(-((self._grid_x - p.x) ** 2 + (self._grid_y - p.y) ** 2) / 12.0)).astype(np.float32)
                for w_idx in self._hearth_word_indices.get(p.id, []):
                    GPUSemanticEngine.set_presence_slice(self._wp_buf, w_idx, local_fp)
        else:
            for p in self.polities:
                GPUSemanticEngine.add_to_presence_slice(self._wp_buf, n_total, np.exp(-((self._grid_x - p.x) ** 2 + (self._grid_y - p.y) ** 2) / 20.0).astype(np.float32), scale=1.5)
        self._wp_dirty = True

    def _overlay_view(self, words: Sequence[Word], x: int, y: int) -> list:
        h = self.hegemony[y, x]
        if float(h.max()) < 0.25:
            return list(words)
        poly = self._channel_to_polity().get(int(np.argmax(h)))
        if poly is None or not poly.lexicon_phonemes:
            return list(words)
        out = []
        for w in words:
            ph = poly.lexicon_phonemes.get(w.id)
            if ph is None:
                out.append(w)
            else:
                arr = np.stack([p.vector for p in ph], axis=0) if ph else np.zeros((0, 10), dtype=np.float32)
                _, plain = render_word_trajectory(arr) if len(arr) > 0 else ("", "")
                out.append(SimpleNamespace(id=w.id, plain_form=plain, usage_frequency=w.usage_frequency, phonemes=ph, tensor=arr))
        return out

    def _overlay_words(self, words: Sequence[Word], poly: Polity | None) -> list[Word]:
        if poly is None or not poly.lexicon_phonemes:
            return list(words)
        out: list[Word] = []
        for w in words:
            if w.id in poly.tabooed_words:
                continue
            ph = poly.lexicon_phonemes.get(w.id)
            if ph:
                wc = w.copy()
                wc.phonemes = [p.drift() for p in ph]
                out.append(wc)
            else:
                out.append(w)
        return out

    def _step_reaction_diffusion_hegemony(self, dt: float) -> None:
        land_mask = self.elev > 0.0
        res_pull = 1.0 + 0.85 * (self.resource_value / (1.0 + self.resource_value))
        river_conduit = self._ensure_terrain_cache()["river_conduit"]
        tot_h_pre = np.sum(self.hegemony, axis=-1)
        dom_ch_pre = np.where(tot_h_pre > 0.25, np.argmax(self.hegemony, axis=-1), -1)
        ch_map_pre = self._channel_to_polity()

        active_polities: list[Polity] = []
        for p in self.polities:
            pid, ch, px, py = p.id, p.channel_idx, p.x, p.y
            u = self.hegemony[..., ch]
            tot_u, u_cap = float(np.sum(u)), float(u[py, px])
            rival_at_cap = float(np.sum(self.hegemony[py, px]) - u_cap)
            if rival_at_cap > u_cap:
                p.is_decapitated = True
            elif u_cap > 1.5 * rival_at_cap:
                p.is_decapitated = False

            if (tot_u < 0.80 or (p.is_decapitated and tot_u < 2.5)) and self.epoch > p.age + 15:
                h_cap = self.hegemony[py, px].copy()
                h_cap[ch] = 0.0
                victor_ch = int(np.argmax(h_cap)) if float(np.max(h_cap)) > 0.15 else -1
                victor = ch_map_pre.get(victor_ch)
                if victor is not None:
                    self.hegemony[..., victor_ch] += 0.50 * u
                    self.events.append(f"Epoch {self.epoch}: {p.name or ('#' + str(pid))} fell and was absorbed by {victor.name or ('#' + str(victor.id))}.")
                else:
                    self.events.append(f"Epoch {self.epoch}: Capital of {p.name or ('#' + str(pid))} fell. Dynasty dissolved.")
                self._free_channel(ch)
                continue

            active_polities.append(p)
            p.prestige = float(self.prestige[py, px])
            self._update_polity_focuses_and_governance(p, dom_mask=(dom_ch_pre == ch))

            institutional_mass = p.prestige * (1.0 + math.log1p(float(self.infrastructure[py, px]))) * (0.75 + 0.35 * p.focuses.get("Civic", 0.5) + 0.25 * p.sacred_focus)
            if not p.is_standardized and institutional_mass > 12.0 and (self.epoch - p.age) > 12:
                p.is_standardized, p.standard_tier, p.standard_epoch = True, 1, self.epoch
                p.canonical_roots = self._select_focus_canonical_roots(p, limit=80)
                self.events.append(f"Epoch {self.epoch}: {p.name or ('#' + str(pid))} codified its Regional Standard Register.")
            elif p.is_standardized and p.standard_tier == 1 and institutional_mass > 24.0:
                p.standard_tier = 2
                if not p.classical_roots:
                    p.classical_roots = {wid: [ph.drift() for ph in plist] for wid, plist in p.canonical_roots.items()}
                self.events.append(f"Epoch {self.epoch}: {p.name or ('#' + str(pid))} rose to Imperial Lingua Franca status.")
            elif p.is_standardized and (self.epoch - p.standard_epoch) >= 40 and p.canonical_roots:
                diffs = [trajectory_distance(np.stack([ph.g for ph in p.lexicon_phonemes[wid]], axis=0), np.stack([ph.g for ph in canon_ph], axis=0)) for wid, canon_ph in list(p.canonical_roots.items())[:25] if p.lexicon_phonemes.get(wid)]
                if diffs and float(np.mean(diffs)) > 0.30:
                    if not p.classical_roots:
                        p.classical_roots = {wid: [ph.drift() for ph in plist] for wid, plist in p.canonical_roots.items()}
                    p.canonical_roots = self._select_focus_canonical_roots(p, limit=80)
                    p.standard_epoch = self.epoch
                    self.events.append(f"Epoch {self.epoch}: {p.name or ('#' + str(pid))} re-codified its Neo-Vernacular Standard.")

        self.polities = active_polities
        self._step_diplomatic_contracts()
        if not self.polities:
            self._seed_unclaimed_clans()
            return

        if self.epoch % 4 == 0 or any(p.geo_dist_cells is None for p in self.polities):
            self._update_geodesic_distances()

        U_stack = np.stack([self.hegemony[..., p.channel_idx] for p in self.polities], axis=-1)
        combat_reach_stack = np.zeros_like(U_stack)
        mindset_diff_stack = np.zeros_like(U_stack)

        exp_drives = []
        for idx, p in enumerate(self.polities):
            martial = p.focuses.get("Martial", 0.4)
            merc = p.focuses.get("Mercantile", 0.4)
            reach_scale = 2.6 + 3.6 * p.centralization + 4.8 * martial + 3.2 * merc * float(self.attention[p.y, p.x, 6]) + 2.5 * p.scarcity_pressure + 2.8 * p.standard_tier
            g_dist = p.geo_dist_cells if p.geo_dist_cells is not None else p.dist_cells
            combat_reach_stack[..., idx] = np.exp(-g_dist / reach_scale)
            mindset_diff_stack[..., idx] = np.sqrt(np.sum((self.attention - self.attention[p.y, p.x]) ** 2, axis=-1)) / 2.6
            exp_drives.append(0.06 + 1.05 * martial + 0.70 * p.scarcity_pressure + 0.35 * merc + 0.35 * p.standard_tier)

        exp_arr = np.array(exp_drives, dtype=np.float32).reshape(1, 1, -1)

        terrain_defense = 1.0 + 0.9 * self.roughness + 0.4 * self.veg + 0.35 * np.log1p(self.infrastructure)
        combat_arr = np.array([0.40 * p.prestige + 0.95 * p.militia_power for p in self.polities], dtype=np.float32)
        id_to_pidx = {p.id: i for i, p in enumerate(self.polities)}
        n_pol = len(self.polities)

        def_boost = np.zeros((n_pol, n_pol), dtype=np.float32)
        for c in self.contracts:
            if c.kind != "Defensive Alliance":
                continue
            ia, ib = id_to_pidx.get(c.party_a), id_to_pidx.get(c.party_b)
            if ia is None or ib is None:
                continue
            pa, pb = self.polities[ia], self.polities[ib]
            d_ab = math.hypot(pa.x - pb.x, pa.y - pb.y)
            fac = 0.45 * math.exp(-d_ab / 18.0)
            def_boost[ia, :] += fac * combat_arr[ib]
            def_boost[ib, :] += fac * combat_arr[ia]
            def_boost[ia, ib] -= fac * combat_arr[ib]
            def_boost[ib, ia] -= fac * combat_arr[ia]

        eff_def = combat_arr[:, np.newaxis] + def_boost
        raw_adv = 1.0 / (1.0 + np.exp(-(combat_arr[np.newaxis, :] - eff_def) / (1.5 + 0.15 * np.minimum(eff_def, combat_arr[np.newaxis, :]))))
        np.fill_diagonal(raw_adv, 0.0)

        adv = raw_adv * 0.22
        tribute_bonus = np.zeros(n_pol, dtype=np.float32)
        for c in self.contracts:
            ia, ib = id_to_pidx.get(c.party_a), id_to_pidx.get(c.party_b)
            if ia is None or ib is None:
                continue
            pa, pb = self.polities[ia], self.polities[ib]
            if c.kind == "War":
                adv[ib, ia] = min(1.0, max(raw_adv[ib, ia] * 1.55, 0.42))
                adv[ia, ib] = min(1.0, raw_adv[ia, ib] * 1.15)
            elif c.kind == "Tributary Vassalage":
                adv[ia, ib] = 0.0
                adv[ib, ia] = 0.0
                trib = min(1.8, 0.20 * pb.prestige)
                tribute_bonus[ia] += trib
                pb.scarcity_pressure = min(1.5, pb.scarcity_pressure + 0.015 * dt)
            elif c.kind == "Trade Pact":
                adv[ia, ib] = 0.0
                adv[ib, ia] = 0.0
                vx, vy = float(pb.x - pa.x), float(pb.y - pa.y)
                seg_len2 = vx * vx + vy * vy + 1e-5
                t_proj = np.clip(((self._grid_x - pa.x) * vx + (self._grid_y - pa.y) * vy) / seg_len2, 0.0, 1.0)
                d2_corr = (self._grid_x - (pa.x + t_proj * vx)) ** 2 + (self._grid_y - (pa.y + t_proj * vy)) ** 2
                corridor = np.exp(-d2_corr / 3.2) * land_mask
                self.permeability = np.clip(self.permeability + 0.18 * corridor, 0.01, 1.0)
                self.border_barrier *= (1.0 - 0.15 * corridor)
                self.scarcity *= (1.0 - 0.12 * corridor)
                self.infrastructure[pa.y, pa.x] = min(50.0, self.infrastructure[pa.y, pa.x] + 0.025 * dt)
                self.infrastructure[pb.y, pb.x] = min(50.0, self.infrastructure[pb.y, pb.x] + 0.025 * dt)
            elif c.kind in ("Defensive Alliance", "Border Truce"):
                adv[ia, ib] = 0.0
                adv[ib, ia] = 0.0

        A = U_stack * combat_reach_stack * exp_arr
        Abar = np.maximum(0.0, A + 0.125 * laplacian_isotropic_2d(A))
        rate = 0.095 / terrain_defense[..., np.newaxis]
        out_loss = rate * U_stack * np.einsum('hwi,ji->hwj', Abar, adv)
        scale = np.minimum(1.0, U_stack / (dt * out_loss + 1e-6))
        loss = scale * out_loss
        gain = rate * Abar * np.einsum('hwj,ji->hwi', U_stack * scale, adv)

        combat_dev = np.sum(loss, axis=-1)
        self.danger_zones = np.maximum(self.danger_zones, np.clip(combat_dev * 0.55, 0.0, 1.0))
        self.pop = np.maximum(0.0, self.pop - np.clip(0.16 * np.tanh(combat_dev * 0.45) * self.pop, 0.0, self.pop * 0.5) * dt)
        self.infrastructure = np.maximum(0.0, self.infrastructure - np.clip(0.20 * np.tanh(combat_dev * 0.55) * self.infrastructure, 0.0, self.infrastructure) * dt)

        unclaimed_mask = (U_stack.sum(axis=-1) < 1.0) & land_mask
        colonization = np.where(unclaimed_mask[..., np.newaxis], 0.042 * Abar * np.clip(self.pop[..., np.newaxis] / 1.4, 0.08, 1.6) * res_pull[..., np.newaxis], 0.0)
        diff_flux_stack = diffuse_masked_2d(U_stack, 0.032 * res_pull * (self.permeability + 0.35 * river_conduit), land_mask) * exp_arr

        for idx, p in enumerate(self.polities):
            ch, px, py = p.channel_idx, p.x, p.y
            u = U_stack[..., idx]
            area_u = float(np.sum(np.tanh(u)))
            source = np.zeros((self.H, self.W), dtype=np.float32)
            if not p.is_decapitated:
                source[py, px] = max(0.45, (p.prestige + tribute_bonus[idx]) * float(np.tanh(self.pop[py, px] * 0.40)) * (1.05 + 0.55 * p.centralization + 0.25 * p.sacred_focus))

            logistical_cap = max(
                8.0,
                (6.0 + 18.0 * p.centralization + 16.0 * p.standard_tier)
                * (0.85 + 0.55 * p.focuses.get("Mercantile", 0.5) + 0.45 * p.focuses.get("Civic", 0.5))
                * float(0.45 + 0.55 * np.tanh(self.pop[py, px] * 0.45)),
            )
            overstretch = 0.045 * (max(0.0, (area_u - logistical_cap) / (logistical_cap + 0.1)) ** 1.35)
            cultural_drag = 0.022 * mindset_diff_stack[..., idx] * (1.1 - p.centralization) * (1.1 - 0.3 * p.sacred_focus)
            k_c = np.clip(1.2 + 0.45 * p.prestige + 0.7 * self.pop, 1.2, 20.0)
            new_u = np.where(
                land_mask,
                np.clip(
                    u + (
                        diff_flux_stack[..., idx] + source + 0.08 * u * (1.0 - u / k_c)
                        + gain[..., idx] + colonization[..., idx]
                        - (0.012 + 0.028 * (1.0 - combat_reach_stack[..., idx]) + cultural_drag + overstretch) * u
                        - loss[..., idx]
                    ) * dt,
                    0.0, 30.0,
                ),
                0.0,
            )
            self.hegemony[..., ch] = np.where(new_u < 0.01, 0.0, new_u)

        if self.epoch % 4 == 3 and self.epoch > 8 and len(self.polities) < self.MAX_POLITIES:
            tot_h = np.sum(self.hegemony, axis=-1)
            dom_ch = np.where(tot_h > 0.25, np.argmax(self.hegemony, axis=-1), -1)
            for idx, p in enumerate(list(self.polities)):
                ch, px, py = p.channel_idx, p.x, p.y
                if float(np.sum(self.hegemony[..., ch])) < 3.5 or (self.epoch - p.last_secession_epoch) < 8:
                    continue
                reach = combat_reach_stack[..., idx]
                m_diff = mindset_diff_stack[..., idx]
                owned = (dom_ch == ch) & (self.pop > 0.50) & (p.dist_cells >= 1.8) & land_mask
                state_hold = (0.35 + 0.90 * p.centralization + 0.45 * p.standard_tier + 0.40 * p.sacred_focus + 0.45 * p.focuses.get("Martial", 0.5)) * (reach + 0.15)
                local_aut = np.log1p(self.pop) * (0.55 + 0.55 * np.log1p(self.infrastructure)) * (0.75 + 0.25 * p.dist_cells / 8.0)
                rebellion_ratio = np.where(owned, (local_aut / np.maximum(0.15, state_hold)) * (0.45 + 0.85 * m_diff + 0.45 * self.scarcity), 0.0)
                max_ratio = float(np.max(rebellion_ratio))
                if max_ratio > 1.0 and self.rng.random() < (1.0 - math.exp(-0.26 * (max_ratio - 1.0))):
                    sy, sx = np.unravel_index(np.argmax(rebellion_ratio), rebellion_ratio.shape)
                    new_id, new_ch = self.next_polity_id, self._alloc_channel()
                    self.next_polity_id += 1
                    new_polity = Polity(
                        id=new_id, name="", literal_meaning="", x=int(sx), y=int(sy),
                        fx=float(sx), fy=float(sy),
                        prestige=float(self.prestige[sy, sx]) * 1.4, color=self.assign_polity_chroma(new_id),
                        age=self.epoch, dist_cells=np.sqrt((self._grid_x - sx) ** 2 + (self._grid_y - sy) ** 2),
                        semantic_vector=self.evaluate_site_semantic_vector(float(sx), float(sy)),
                        channel_idx=new_ch, centralization=float(np.clip(0.32 + 0.10 * float(self.infrastructure[sy, sx]), 0.2, 0.9)),
                        lexicon_phonemes={wid: [ph.drift() for ph in plist] for wid, plist in p.lexicon_phonemes.items()},
                        lexicon_history={wid: [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in hlist] for wid, hlist in p.lexicon_history.items()},
                        classical_roots={wid: [ph.drift() for ph in plist] for wid, plist in (p.classical_roots or p.canonical_roots).items()},
                        tabooed_words=dict(p.tabooed_words), rival_polity_id=p.id,
                    )
                    self._update_polity_focuses_and_governance(new_polity)
                    OnomasticsEngine.init_polity_onomastics(self, new_polity)
                    self._assign_polity_name(new_polity)
                    schism_pool = [w for w in self.lexical_manifold[:80] if w.id in new_polity.lexicon_phonemes and w.id not in new_polity.tabooed_words]
                    if schism_pool:
                        schism_pool.sort(key=lambda w: -(0.5 * w.vector.sociality + 0.5 * w.vector.potency))
                        for ow in schism_pool[:3]:
                            OnomasticsEngine.coin_taboo_replacement(self, new_polity, ow, f"Secession schism from {p.name or f'Polity #{p.id}'}")
                    self.typology[sy, sx, 0] = float(np.clip(self.typology[sy, sx, 0] + self.rng.normal(0.0, 0.12), 0.08, 0.92))
                    self.polities.append(new_polity)
                    p.last_secession_epoch = self.epoch

                    rebel_basin = np.exp(-((self._grid_x - sx) ** 2 + (self._grid_y - sy) ** 2) / 3.2)
                    self.hegemony[..., new_ch] = np.where(owned, 5.5 * rebel_basin, 0.0)
                    self.hegemony[..., ch] = np.where(self.hegemony[..., new_ch] > 1.0, self.hegemony[..., ch] * 0.12, self.hegemony[..., ch])
                    border_mask = (rebel_basin > 0.2) & (rebel_basin < 0.8)
                    self.border_barrier = np.maximum(self.border_barrier, 0.95 * border_mask)
                    self.danger_zones = np.maximum(self.danger_zones, 1.0 * border_mask)
                    self.events.append(f"Epoch {self.epoch}: {new_polity.name} broke away from {p.name} at ({sx}, {sy}).")
                    break

        if self.epoch % 3 == 1:
            self._seed_unclaimed_clans()

    def _step_lexical_presence_and_drift(self, dt: float) -> None:
        n_words, land_mask = len(self.lexical_manifold), self.elev > 0.0
        rho = np.exp(-0.85 * np.maximum(0.0, self.elev))
        self.phonetic_bias[..., 8] += 0.05 * (np.clip(0.40 * (1.0 - rho) - 0.50 * self.hum * np.maximum(0.0, 0.30 - self.elev), -0.30, 0.30) - self.phonetic_bias[..., 8]) * dt
        self.phonetic_bias[..., 7] += 0.05 * (np.clip(-0.50 * (1.0 - rho) * (1.0 - self.hum), -0.60, 0.0) - self.phonetic_bias[..., 7]) * dt

        coh, force = self.attention[..., 2] - 1.0, self.attention[..., 3] - 1.0
        self.phonetic_drift_field[..., 4] += 0.025 * (np.clip(0.08 * coh - 0.06 * force, -0.18, 0.18) - self.phonetic_drift_field[..., 4]) * dt
        self.phonetic_drift_field[..., 6] += 0.025 * (np.clip(0.06 * coh, -0.12, 0.12) - self.phonetic_drift_field[..., 6]) * dt
        self.phonetic_drift_field[..., 8] += 0.025 * (np.clip(0.10 * force, -0.20, 0.20) - self.phonetic_drift_field[..., 8]) * dt

        id_to_idx = {w.id: idx for idx, w in enumerate(self.lexical_manifold)}
        for p in self.polities:
            if p.is_standardized and p.channel_idx < self.hegemony.shape[-1]:
                standard_pull = 0.03 * p.centralization * (1.0 + 0.5 * p.sacred_focus) * self.hegemony[..., p.channel_idx] * (1.0 / (1.0 + p.dist_cells * 0.08)) * self.permeability
                self.phonetic_drift_field *= np.clip(1.0 - standard_pull * dt, 0.0, 1.0)[..., np.newaxis]

        std_pols = [p for p in self.polities if p.is_standardized and p.canonical_roots and p.channel_idx < self.hegemony.shape[-1]]
        if std_pols:
            sp = std_pols[self.epoch % len(std_pols)]
            boost = (0.04 * self.hegemony[..., sp.channel_idx] * sp.centralization * self.permeability).astype(np.float32)
            for root_id in sp.canonical_roots.keys():
                if (w_idx := id_to_idx.get(root_id)) is not None:
                    GPUSemanticEngine.add_presence_point_masked(self._wp_buf, w_idx, boost)
            self._wp_dirty = True

        self.phonetic_drift_field = np.clip(self.phonetic_drift_field + diffuse_masked_2d(self.phonetic_drift_field, 0.015 * self.permeability, land_mask) * dt, -0.45, 0.45)
        if n_words > 0:
            GPUSemanticEngine.step_word_presence(self._wp_buf, n_words, 0.035 * self.permeability, land_mask, self.pop, dt_scale=0.70)
            self._wp_dirty = True

        total_global_pop, total_infra = float(np.sum(self.pop[land_mask])), float(np.sum(self.infrastructure[land_mask]))
        global_target = int(400 + 2800 * math.tanh(total_global_pop * 0.004) + 700 * math.tanh(total_infra * 0.015) + 40 * max(1, len(self.polities)))
        settled_y, settled_x = np.nonzero((self.pop > 0.25) & land_mask)

        if len(settled_y) > 0 and n_words < global_target:
            batch = max(1, min(4, int(math.ceil(((global_target - n_words) / float(global_target)) * 6.0))))
            pw = self.pop[settled_y, settled_x].astype(np.float64)
            sample_indices = self.rng.choice(len(settled_y), size=min(batch, len(settled_y)), replace=False, p=pw / pw.sum())
            max_fam = max((w.derivation.root_family_id for w in self.lexical_manifold), default=0)
            ch_map = self._channel_to_polity()

            for s_idx in sample_indices:
                sy, sx = int(settled_y[s_idx]), int(settled_x[s_idx])
                cell_pop = float(self.pop[sy, sx])
                env_site = SimpleNamespace(altitude=float(self.elev[sy, sx]), humidity=float(self.hum[sy, sx]), temperature=float(self.temp[sy, sx]), vegetation=float(self.veg[sy, sx]), fauna=float(self.fauna[sy, sx]), roughness=float(self.roughness[sy, sx]), population=cell_pop)
                prof_site = LanguageProfile(name=f"Site_{sx}_{sy}", head_directionality=float(self.typology[sy, sx, 0]), synthesis_index=float(self.typology[sy, sx, 1]), syllable_complexity=float(self.typology[sy, sx, 2]))

                local_scores = self.get_presence_column(sx, sy)
                all_act_idx = np.where(local_scores > 0.04)[0]
                all_active = [self.lexical_manifold[int(idx)] for idx in all_act_idx]
                act_vecs = np.stack([w.vector.data for w in all_active], axis=0) if all_active else np.zeros((0, 7), dtype=np.float32)
                raw_act = all_act_idx[np.argsort(-local_scores[all_act_idx])[:120]] if len(all_act_idx) > 120 else all_act_idx
                raw_active_local = [self.lexical_manifold[int(idx)] for idx in raw_act]

                h_cell = self.hegemony[sy, sx]
                dom_pol = ch_map.get(int(np.argmax(h_cell))) if float(h_cell.max()) >= 0.25 else None

                active_local = self._overlay_words(raw_active_local, dom_pol)
                local_pool = active_local if len(active_local) >= 6 else self._overlay_words(self.lexical_manifold[-60:], dom_pol)
                ext_counts, ext_forms = None, None
                if dom_pol is not None:
                    if dom_pol._cached_inv_counts is None or dom_pol._cached_plain_forms is None:
                        overlaid = self._overlay_view(local_pool, sx, sy)
                        dom_pol._cached_inv_counts, dom_pol._cached_plain_forms = inventory_counts(overlaid), {w.plain_form for w in overlaid}
                    ext_counts, ext_forms = dom_pol._cached_inv_counts, dom_pol._cached_plain_forms

                new_word, max_fam = LexiconGenerator.coin_site_word(
                    self.rng, self.epoch, float(self.elev[sy, sx]), float(self.discharge[sy, sx]),
                    env_site, prof_site, active_local, act_vecs, local_pool, active_local + self.lexical_manifold[-40:],
                    ext_counts, ext_forms, dom_pol.name if dom_pol else "Frontier", max_fam,
                )
                if new_word is None:
                    continue

                new_word.origin_polity_id = dom_pol.id if dom_pol else None
                self.lexical_manifold.append(new_word)
                new_idx = len(self.lexical_manifold) - 1
                if dom_pol is not None:
                    dom_pol.lexicon_phonemes[new_word.id] = list(new_word.phonemes)
                    dom_pol.lexicon_history[new_word.id] = [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in new_word.history]
                    if dom_pol._cached_plain_forms is not None:
                        dom_pol._cached_plain_forms.add(new_word.plain_form)
                    dom_pol._cached_inv_counts = None

                self._wp_buf = GPUSemanticEngine.ensure_presence_capacity(self._wp_buf, new_idx + 1)
                d2 = (self._grid_x - sx) ** 2 + (self._grid_y - sy) ** 2
                GPUSemanticEngine.set_presence_slice(self._wp_buf, new_idx, (float(np.clip(2.5 * math.log1p(cell_pop * 1.5), 1.2, 4.0)) * np.exp(-d2 / 16.0)).astype(np.float32))
                self._wp_dirty = True

        if n_words > 0:
            chunk = max(1, (n_words + 7) // 8)
            start = self._drift_cursor % n_words
            end = min(n_words, start + chunk)
            self._drift_cursor = 0 if end >= n_words else end
            for offset_i, peak in enumerate(np.max(self.word_presence[start:end], axis=(1, 2))):
                w = self.lexical_manifold[start + offset_i]
                p_idle = math.exp(-float(peak) / 0.14)
                if self.rng.random() < p_idle:
                    w.epochs_idle += 8
                    if w.generation_born > 0 and self.rng.random() < (1.0 - math.exp(-((w.epochs_idle / 42.0) ** 2))):
                        if not w.is_archaic and self.rng.random() < 0.45:
                            w.vector = w.vector.drift(self.rng.normal(0.0, 0.085, size=7))
                            w.epochs_idle = 0
                        else:
                            w.is_archaic = True
                else:
                    w.epochs_idle = max(0, w.epochs_idle - 4)
                    if w.is_archaic and self.rng.random() < (1.0 - p_idle) * 0.30:
                        w.is_archaic = False

    def _step_phonology(self) -> None:
        if not self.polities or not self.lexical_manifold:
            return
        top_pol = max(self.polities, key=lambda pol: pol.prestige)
        for _ in range(min(3, max(1, (len(self.polities) + 15) // 16))):
            p = self.polities[self._phono_cursor % len(self.polities)]
            self._phono_cursor += 1
            pres = self.get_presence_column(p.x, p.y)
            valid = np.flatnonzero(pres > 0.02)
            if len(valid) < 12:
                continue
            if len(valid) > self.phonology_cohort:
                ranked = valid[np.argsort(-pres[valid])]
                top = np.concatenate([ranked[:130], self.rng.choice(ranked[130:], size=self.phonology_cohort - 130, replace=False)])
            else:
                top = valid

            env = SimpleNamespace(altitude=float(self.elev[p.y, p.x]), humidity=float(self.hum[p.y, p.x]), temperature=float(self.temp[p.y, p.x]), vegetation=float(self.veg[p.y, p.x]), fauna=float(self.fauna[p.y, p.x]), roughness=float(self.roughness[p.y, p.x]), population=float(self.pop[p.y, p.x]))
            prof = LanguageProfile(name=f"P_{p.id}", head_directionality=float(self.typology[p.y, p.x, 0]), synthesis_index=float(self.typology[p.y, p.x, 1]), syllable_complexity=float(self.typology[p.y, p.x, 2]))
            bases = [self.lexical_manifold[int(i)] for i in top]
            proxies = [Word(word_id=b.id, vector=b.vector, phonemes=list(p.lexicon_phonemes.get(b.id, b.phonemes)), derivation=b.derivation, category=b.category, usage_frequency=float(0.5 + 3.0 * pres[int(i)]), generation_born=b.generation_born, origin_polity_id=b.origin_polity_id) for b, i in zip(bases, top)]
            old_plains = {px.id: px.plain_form for px in proxies}

            accepted_events: list[tuple[set[int], str]] = []
            for _ in range(self.phonology_steps):
                res = sound_change_step(proxies, self.rng, T=0.05, env=env, profile=prof)
                if res.get("accepted") and res.get("mutated_ids"):
                    kind = res["kind"]
                    ev = f"Merged /{res['symbol']}/ → /{res['target']}/" if kind == "merge" else (f"Eroded /{res['symbol']}/" if kind == "erode" else f"Shifted /{res['symbol']}/")
                    accepted_events.append((res["mutated_ids"], ev))

            for b, px in zip(bases, proxies):
                p.lexicon_phonemes[b.id] = list(px.phonemes)
                if accepted_events and px.plain_form != old_plains[b.id]:
                    ev_txt = "; ".join(ev for mids, ev in accepted_events if b.id in mids)
                    if ev_txt:
                        hist = p.lexicon_history.setdefault(b.id, [PhoneticHistoryEntry(e.epoch, e.tensor.copy(), e.event) for e in b.history])
                        if not hist or render_word_trajectory(hist[-1].tensor)[1] != px.plain_form:
                            hist.append(PhoneticHistoryEntry(epoch=self.epoch, tensor=px.tensor.copy(), event=ev_txt))
                        if (b.origin_polity_id == p.id) or (b.origin_polity_id is None and p is top_pol):
                            b.record_evolution(self.epoch, px.phonemes, event=ev_txt, min_divergence=0.04)
            p._cached_inv_counts, p._cached_plain_forms = None, None

    def step(self, dt: float = 1.0) -> None:
        self.epoch += 1
        self._probe_cache.clear()
        self._probe_words_cache.clear()
        GeographyEngine.update_climate(self, self.epoch)

        tc = self._ensure_terrain_cache()
        land_mask, mobility = self.elev > 0.0, tc["mobility"]
        is_shallow = (self.elev <= 0.0) & (self.elev > -0.24)
        eff_mobility = mobility + np.where(is_shallow, 0.032 * np.tanh(self.infrastructure * 0.20), 0.0) + 0.025 * tc["river_conduit"]

        harbor_hub = tc["coast_edge"] * (1.25 + 0.90 * tc["river_conduit"])
        agg_pot = np.tanh(self.prestige * 0.25) * 1.6 + np.log1p(self.infrastructure * 0.30) * 0.7 + tc["river_junction"] + harbor_hub
        urban_flux = conservative_flux_divergence_2d(self.pop, agg_pot, eff_mobility * 0.50, mask=land_mask)

        C_m, S_c = self.attention[..., 0], self.attention[..., 5]
        _, caloric_demand, net_cal = self._compute_caloric_balance()

        # Spatial food surplus redistribution from fertile hinterlands toward urban hubs
        cal_surplus = np.maximum(0.0, net_cal)
        surplus_import = diffuse_masked_2d(cal_surplus, 0.16 * (self.permeability + 0.35 * tc["river_conduit"]), land_mask)
        eff_net_cal = net_cal + 0.55 * np.maximum(0.0, surplus_import)
        self.scarcity = np.where(land_mask, np.clip(-eff_net_cal / np.maximum(0.1, caloric_demand), 0.0, 1.5), 0.0)

        tech_tier1 = 1.0 / (1.0 + np.exp(-4.5 * (self.infrastructure - 0.70)))
        tech_tier2 = 1.0 / (1.0 + np.exp(-1.2 * (self.infrastructure - 4.50)))
        K_eff = np.maximum(
            0.05,
            np.minimum(
                self.capacity * (1.65 + 0.55 * tech_tier2),
                0.55 + np.maximum(0.0, self.capacity * 1.65 - 0.55) * tech_tier1,
            ),
        )
        starvation = 0.15 * self.pop * (self.scarcity ** 1.3)
        pop_growth = np.where(eff_net_cal >= 0, 0.095 * self.pop * np.tanh(2.5 * eff_net_cal / np.maximum(0.2, caloric_demand)) * (1.0 - self.pop / K_eff), 0.0)

        threat_gy, threat_gx = np.gradient(np.sum(self.hegemony, axis=-1))
        res_gy, res_gx = np.gradient(self.resource_value)
        past_gy, past_gx = np.gradient(self.veg * 0.5 + (self.fauna + self.herds) * 0.7 + np.tanh(self.discharge) * 0.6)
        is_thr = (self.danger_zones > 0.25) | ((np.sqrt(threat_gx ** 2 + threat_gy ** 2) > 0.3) & (self.pop < 1.2))
        self.migration_vx = np.where(is_thr, -threat_gx * 0.55, np.where(self.scarcity > 0.15, res_gx * 0.45, past_gx * 0.35))
        self.migration_vy = np.where(is_thr, -threat_gy * 0.55, np.where(self.scarcity > 0.15, res_gy * 0.45, past_gy * 0.35))

        ref_flux = conservative_advection_divergence_2d(self.pop, self.migration_vx, self.migration_vy, eff_mobility * np.clip(self.attention[..., 6] / 1.5, 0.5, 2.0), mask=land_mask)
        self.pop = np.where(land_mask, np.clip(self.pop + (diffuse_masked_2d(self.pop, eff_mobility, land_mask) + pop_growth - starvation + urban_flux + ref_flux) * dt, 0.0, 25.0), 0.0)

        # Polity infrastructure bias & sacred cohesion maps
        infra_bias_lut = np.ones(self.hegemony.shape[-1], dtype=np.float32)
        sacred_lut = np.zeros(self.hegemony.shape[-1], dtype=np.float32)
        for p in self.polities:
            infra_bias_lut[p.channel_idx] = 0.65 + 0.85 * p.infrastructure_bias
            sacred_lut[p.channel_idx] = p.sacred_focus
        tot_h_cur = np.sum(self.hegemony, axis=-1)
        dom_ch_cur = np.where(tot_h_cur > 0.25, np.argmax(self.hegemony, axis=-1), -1)
        polity_infra_mult = np.where(dom_ch_cur >= 0, infra_bias_lut[np.maximum(0, dom_ch_cur)], 1.0)
        sacred_field = np.where(dom_ch_cur >= 0, sacred_lut[np.maximum(0, dom_ch_cur)], 0.0)

        labor_surplus = np.clip(eff_net_cal / np.maximum(0.1, caloric_demand), 0.0, 2.0)
        infra_growth = 0.055 * self.pop * (0.25 + 0.85 * labor_surplus) * (C_m / 1.1) * (S_c / 1.1) * polity_infra_mult
        infra_spill = diffuse_masked_2d(np.log1p(self.infrastructure), 0.014 * (self.permeability + 0.40 * tc["river_conduit"]), land_mask)
        self.infrastructure = np.where(land_mask, np.clip(self.infrastructure + (infra_growth + np.maximum(0.0, infra_spill) - (0.007 * self.infrastructure + 0.0010 * (self.infrastructure ** 2))) * dt, 0.0, 50.0), 0.0)
        self.prestige = np.where(land_mask, self.pop * (1.0 + 0.40 * np.log1p(self.infrastructure)) * (1.0 + 0.22 * sacred_field), 0.0)

        self._step_reaction_diffusion_hegemony(dt)
        self._step_lexical_presence_and_drift(dt)
        self._step_phonology()
        OnomasticsEngine.evolve_onomastics_and_toponyms(self)
        if self.epoch % 6 == 3:
            OnomasticsEngine.discover_and_update_landmarks(self)

        real_coast = tc["coast_edge"]
        target_A = np.zeros_like(self.attention)
        target_A[..., 0] = 0.20 + 0.90 * np.maximum(0.0, self.elev) + 0.50 * (1.0 - self.veg)
        target_A[..., 1] = 0.20 + 1.20 * (self.fauna + self.herds) * 0.45 + 0.60 * self.veg
        target_A[..., 2] = 0.25 + 0.85 * (1.0 - np.abs(self.hum - 0.55)) * (1.0 - np.abs(self.temp - 0.55))
        target_A[..., 3] = 0.20 + 0.80 * np.maximum(0.0, self.elev) + 0.80 * np.tanh(self.infrastructure * 0.20) + 0.90 * self.scarcity
        target_A[..., 4] = 0.20 + 0.70 * np.tanh(self.pop * 0.35) + 0.50 * np.tanh(self.infrastructure * 0.25) + 0.40 * np.tanh(self.discharge * 0.40) + 0.40 * real_coast
        target_A[..., 5] = 0.15 + 1.20 * np.tanh(self.pop * 0.35) + 0.40 * np.tanh(self.infrastructure * 0.20)
        target_A[..., 6] = 0.20 + 1.10 * real_coast + 0.60 * np.tanh(self.infrastructure * 0.25)

        target_A = 7.0 * (target_A / np.maximum(0.1, np.sum(target_A, axis=-1, keepdims=True)))
        self.attention = np.clip(self.attention + (0.06 * (target_A - self.attention) + diffuse_masked_2d(self.attention, self.permeability * (0.010 + 0.025 * np.tanh(self.prestige * 0.20)), land_mask)) * dt, 0.02, 7.0)
        self.attention = 7.0 * (self.attention / np.maximum(0.1, np.sum(self.attention, axis=-1, keepdims=True)))

        tot_heg = np.sum(self.hegemony, axis=-1, keepdims=True)
        advect_h = np.zeros((self.H, self.W), dtype=np.float32)
        advect_s = np.zeros((self.H, self.W), dtype=np.float32)
        for p in self.polities:
            if p.channel_idx < self.hegemony.shape[-1]:
                share = self.hegemony[..., p.channel_idx] / np.maximum(0.05, tot_heg[..., 0])
                advect_h += 0.006 * share * (self.typology[p.y, p.x, 0] - self.typology[..., 0])
                advect_s += 0.006 * share * (self.typology[p.y, p.x, 1] - self.typology[..., 1])

        mig_speed = np.sqrt(self.migration_vx ** 2 + self.migration_vy ** 2)
        contact_turb = 1.0 - (1.0 - 0.75 / (1.0 + np.exp(-6.0 * (self.danger_zones - 0.30)))) * (1.0 - 0.75 / (1.0 + np.exp(-8.0 * (mig_speed - 0.18))))
        creole = -0.35 * contact_turb * np.maximum(0.0, self.typology[..., 1] - 0.18)
        target_T = np.stack([
            0.50 + 0.25 * np.tanh((self.attention[..., 6] - self.attention[..., 5]) * 0.4) + advect_h,
            0.15 + 0.70 / (1.0 + np.exp(-2.5 * (np.tanh(self.pop * 0.5) - np.maximum(0.0, self.elev) * 0.4))) + advect_s - 0.020 * (self.typology[..., 1] ** 2) - 0.025 * np.tanh(self.pop * 0.35) + creole,
            0.15 + 0.70 / (1.0 + np.exp(-3.5 * (np.maximum(0.0, self.elev) * 1.5 - self.hum * 1.2))) - 0.030 * np.tanh(self.pop * 0.40),
        ], axis=-1)
        self.typology = np.clip(self.typology + (0.04 * (target_T - self.typology) + diffuse_masked_2d(self.typology, 0.02 * self.permeability, land_mask)) * dt, 0.05, 0.95)
        self.phonetic_bias = np.clip(self.phonetic_bias + diffuse_masked_2d(self.phonetic_bias, 0.015 * self.permeability, land_mask) * dt, -0.45, 0.45)

        self.border_barrier *= 0.97
        self.danger_zones *= 0.90
        ghx, ghy = np.gradient(self.typology[..., 0])
        gsx, gsy = np.gradient(self.typology[..., 1])
        self.permeability = np.clip((tc["slope_exp"] / (1.0 + np.exp(16.0 * (np.sqrt(ghx**2 + ghy**2 + gsx**2 + gsy**2) - 0.22)))) * (1.0 - self.border_barrier), 0.01, 1.0)

    def get_cell_state(self, x: float, y: float) -> dict:
        xf = float(np.clip(x, 0.0, self.W - 1.0))
        yf = float(np.clip(y, 0.0, self.H - 1.0))
        c, r = int(round(xf)), int(round(yf))

        elev = float(self._bilerp(self.elev, xf, yf))
        temp = float(self._bilerp(self.temp, xf, yf))
        hum = float(self._bilerp(self.hum, xf, yf))
        veg = float(self._bilerp(self.veg, xf, yf))
        fauna = float(self._bilerp(self.fauna, xf, yf) + self._bilerp(self.herds, xf, yf))
        soil_h = float(self._bilerp(self.soil_health, xf, yf))
        cell_p = float(self._bilerp(self.pop, xf, yf))
        cap = float(self._bilerp(self.capacity, xf, yf))
        infra = float(self._bilerp(self.infrastructure, xf, yf))
        prest = float(self._bilerp(self.prestige, xf, yf))
        attn_v = self._bilerp(self.attention, xf, yf)
        typo_v = self._bilerp(self.typology, xf, yf)
        pbias_v = self._bilerp(self.phonetic_bias, xf, yf)
        pdrift_v = self._bilerp(self.phonetic_drift_field, xf, yf)
        perm = float(self._bilerp(self.permeability, xf, yf))
        scarc = float(self._bilerp(self.scarcity, xf, yf))

        h_vals = self._bilerp(self.hegemony, xf, yf)
        tot_h, max_h = float(np.sum(h_vals)), float(np.max(h_vals))
        dom_ch = int(np.argmax(h_vals)) if max_h >= 0.25 else -1
        dom_polity = self._channel_to_polity().get(dom_ch)
        is_danger = float(self._bilerp(self.danger_zones, xf, yf)) > 0.35

        tier = (
            "Open Ocean" if elev <= 0.0
            else ("Regional Metropolis" if (infra >= 10.0 and cell_p >= 3.5)
            else ("Walled Town / Port" if (infra >= 2.4 and cell_p >= 1.15)
            else ("Agrarian Village" if (infra >= 1.2 and cell_p >= 0.65)
            else ("Nomadic Camp / Station" if cell_p >= 0.15
            else ("Abandoned Ruins" if infra >= 1.2 else "Wilderness")))))
        )

        name_map = {pol.id: (pol.name or f"Polity #{pol.id}") for pol in self.polities}
        pol_contracts = [
            ct.to_dict(name_map, epoch=self.epoch)
            for ct in self.contracts
            if dom_polity and (ct.party_a == dom_polity.id or ct.party_b == dom_polity.id)
        ] if dom_polity else []

        _, _, net_cal_grid = self._compute_caloric_balance()
        net_cal = float(self._bilerp(net_cal_grid, xf, yf))

        mvx, mvy = float(self._bilerp(self.migration_vx, xf, yf)), float(self._bilerp(self.migration_vy, xf, yf))
        spd = math.hypot(mvx, mvy)
        if cell_p < 0.05 or elev <= 0.0:
            mig_str = "None (Uninhabited)"
        elif spd < 0.06:
            mig_str = "Stationary Settled Population"
        else:
            ang = math.atan2(-mvy, mvx) * 180.0 / math.pi
            dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
            heading = dirs[int(((ang + 22.5) % 360) // 45)]
            motive = "Fleeing Conflict" if is_danger else ("Resource Migration" if scarc > 0.15 else "Pastoral Grazing")
            mig_str = f"Migrating {heading} ({round(spd * 4.2, 1)} km/yr) — {motive}"

        return {
            "x": round(xf, 2), "y": round(yf, 2), "ix": c, "iy": r,
            "elevation": round(elev, 3), "temperature": round(temp, 3),
            "humidity": round(hum, 3), "vegetation": round(veg, 3),
            "fauna": round(fauna, 3), "soil_health": round(soil_h, 2),
            "population": round(cell_p, 3), "carrying_capacity": round(cap, 3),
            "infrastructure": round(infra, 2), "settlement_tier": tier, "migration_activity": mig_str,
            "net_calories": round(net_cal, 2), "scarcity": round(scarc, 3), "prestige": round(prest, 2),
            "attention": [round(float(v), 3) for v in attn_v],
            "head_directionality": round(float(typo_v[0]), 3), "synthesis_index": round(float(typo_v[1]), 3),
            "syllable_complexity": round(float(typo_v[2]), 3),
            "phonetic_bias": [round(float(v), 3) for v in pbias_v], "phonetic_drift": [round(float(v), 3) for v in pdrift_v],
            "permeability": round(perm, 3), "is_danger_zone": is_danger,
            "polity": {
                "dominant_id": dom_polity.id if dom_polity else -1,
                "name": dom_polity.name if dom_polity else "Unclaimed Territory",
                "literal_meaning": dom_polity.literal_meaning if dom_polity else "Wilderness",
                "government_type": dom_polity.government_type if dom_polity else "None",
                "dominant_focus": dom_polity.dominant_focus if dom_polity else "None",
                "focuses": {k: round(v, 2) for k, v in dom_polity.focuses.items()} if dom_polity else {},
                "militia_power": round(dom_polity.militia_power, 2) if dom_polity else 0.0,
                "scarcity_pressure": round(dom_polity.scarcity_pressure, 2) if dom_polity else 0.0,
                "institutionalization": round(min(1.0, 0.12 + 0.68 * dom_polity.centralization + (0.20 if dom_polity.is_standardized else 0.0)), 2) if dom_polity else 0.0,
                "contracts": pol_contracts,
                "is_standardized": dom_polity.is_standardized if dom_polity else False,
                "standard_tier": dom_polity.standard_tier if dom_polity else 0,
                "standard_epoch": dom_polity.standard_epoch if dom_polity else 0,
                "rival_polity_id": dom_polity.rival_polity_id if dom_polity else None,
                "control_percentage": round(float(h_vals[dom_ch] / max(0.01, tot_h)) * 100.0, 1) if dom_polity else 0.0,
                "is_capital": any(math.hypot(p.x - xf, p.y - yf) < 0.75 for p in self.polities),
                "color": dom_polity.color if dom_polity else [80, 80, 80],
            },
        }