"""
graphemics.py — 45-Degree Quantized Stone, Connected-Component Topology,
Translation-Centered Visual Features, Biomechanical Stroke Physics, and Round-Robin Annealing.
Parallel to phonetics.py / lexicon.py in the EvoLangDiff Engine.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, Sequence
import numpy as np


MediumType = Literal["clay", "stone", "papyrus", "paper"]
FrameStyle = Literal["lattice", "left_spine", "top_roof", "right_spine", "baseline_runner", "symmetric"]

_ASSYRIC_WEDGES = np.array([
    [ 0.44,  0.00, 0.0, 0.06, 0.86],
    [ 0.00,  0.46, 0.0, 0.06, 0.86],
    [ 0.34,  0.34, 0.0, 0.06, 0.82],
    [-0.34,  0.34, 0.0, 0.06, 0.82],
    [ 0.20,  0.14, 0.0, 0.04, 0.94],
], dtype=np.float32)

_DIR_ANGLES = np.linspace(-math.pi, math.pi, 8, endpoint=False, dtype=np.float32)
_CLOSED_THRESH = 1.82 * math.pi


# -----------------------------------------------------------------------------
# 1. SURFACE PHYSICS & DUCTUS PROFILE
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MediumSpec:
    name: MediumType
    drag_cost: float
    curve_cost: float
    lift_cost: float
    pressure_cost: float
    nib_anisotropy: float
    speed_penalty: float
    time_pressure: float
    preferred_angle: float
    dir_cost: float
    wedge_snap: float
    angle_snap: float
    min_strokes: int


MEDIUM_SPECS: dict[MediumType, MediumSpec] = {
    "clay": MediumSpec(
        name="clay", drag_cost=0.35, curve_cost=6.00,
        lift_cost=0.04, pressure_cost=0.10, nib_anisotropy=0.10, speed_penalty=2.80,
        time_pressure=0.01, preferred_angle=0.25 * math.pi, dir_cost=0.40,
        wedge_snap=2.20, angle_snap=3.50, min_strokes=3,
    ),
    "stone": MediumSpec(
        # Right-handed chisel cuts naturally SW (135°) at crisp 45° multiples!
        name="stone", drag_cost=0.22, curve_cost=6.80,
        lift_cost=0.05, pressure_cost=1.40, nib_anisotropy=0.15, speed_penalty=1.60,
        time_pressure=0.02, preferred_angle=0.75 * math.pi, dir_cost=1.15,
        wedge_snap=0.00, angle_snap=6.20, min_strokes=2,
    ),
    "papyrus": MediumSpec(
        name="papyrus", drag_cost=0.14, curve_cost=0.14,
        lift_cost=0.65, pressure_cost=1.10, nib_anisotropy=1.10, speed_penalty=0.22,
        time_pressure=0.26, preferred_angle=0.25 * math.pi, dir_cost=1.20,
        wedge_snap=0.00, angle_snap=0.65, min_strokes=2,
    ),
    "paper": MediumSpec(
        name="paper", drag_cost=0.10, curve_cost=0.10,
        lift_cost=1.45, pressure_cost=1.00, nib_anisotropy=0.35, speed_penalty=0.08,
        time_pressure=0.52, preferred_angle=0.25 * math.pi, dir_cost=1.35,
        wedge_snap=0.00, angle_snap=0.35, min_strokes=2,
    ),
}


@dataclass
class DuctusProfile:
    nib_angle: float = 0.22
    mean_speed: float = 0.45
    mean_intensity: float = 0.50
    slant: float = 0.0
    frame_style: FrameStyle = "left_spine"
    anchor_mode: Literal["baseline_sit", "ceiling_hang", "centered"] = "centered"
    ligature_bar: float = 0.0
    angle_quantization: int = 0

    def copy(self) -> DuctusProfile:
        return DuctusProfile(
            nib_angle=self.nib_angle,
            mean_speed=self.mean_speed,
            mean_intensity=self.mean_intensity,
            slant=self.slant,
            frame_style=self.frame_style,
            anchor_mode=self.anchor_mode,
            ligature_bar=self.ligature_bar,
            angle_quantization=self.angle_quantization,
        )

    @classmethod
    def for_medium(cls, medium: MediumType, ritual_focus: float = 0.5, mercantile_focus: float = 0.5) -> DuctusProfile:
        if medium == "clay":
            return cls(nib_angle=0.15, mean_speed=0.06, mean_intensity=0.86, slant=0.0, frame_style="lattice", anchor_mode="centered", ligature_bar=0.0, angle_quantization=8)
        if medium == "stone":
            return cls(nib_angle=0.12, mean_speed=0.12, mean_intensity=0.48, slant=0.0, frame_style="left_spine", anchor_mode="baseline_sit", ligature_bar=0.0, angle_quantization=8)
        if medium == "papyrus":
            f_style: FrameStyle = "top_roof" if ritual_focus >= 0.52 else "right_spine"
            return cls(nib_angle=0.28, mean_speed=0.38 + 0.14 * mercantile_focus, mean_intensity=0.50, slant=-0.06 * mercantile_focus, frame_style=f_style, anchor_mode="ceiling_hang" if ritual_focus > 0.55 else "baseline_sit", ligature_bar=0.25 * ritual_focus, angle_quantization=0)
        f_paper: FrameStyle = "baseline_runner" if mercantile_focus >= 0.70 else "left_spine"
        return cls(nib_angle=0.34, mean_speed=0.60 + 0.16 * mercantile_focus, mean_intensity=0.52, slant=-0.14 * mercantile_focus, frame_style=f_paper, anchor_mode="baseline_sit", ligature_bar=0.35 * mercantile_focus, angle_quantization=0)


# -----------------------------------------------------------------------------
# 2. EXACT GEOMETRY SAMPLING & STRICT BOUNDING CLAMP
# -----------------------------------------------------------------------------

def sample_stroke_points(st: np.ndarray, n_samples: int = 17) -> np.ndarray:
    x0, y0, dx, dy, sweep = float(st[0]), float(st[1]), float(st[2]), float(st[3]), float(st[4])
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)

    if abs(sweep) >= _CLOSED_THRESH:
        rx, ry = max(0.09, abs(dx)), max(0.09, abs(dy))
        ang = (2.0 * math.pi if sweep >= 0 else -2.0 * math.pi) * t
        return np.stack([x0 + rx * np.cos(ang), y0 + ry * np.sin(ang)], axis=-1)

    if abs(sweep) < 0.18:
        return np.stack([x0 + dx * t, y0 + dy * t], axis=-1)

    c = math.hypot(dx, dy)
    if c < 1e-4:
        return np.tile(np.array([[x0, y0]], dtype=np.float32), (n_samples, 1))
    alpha = max(0.09, min(0.92 * math.pi, abs(sweep) * 0.5))
    R = c / (2.0 * math.sin(alpha))
    dc = R * math.cos(alpha)
    s = 1.0 if sweep >= 0 else -1.0
    nx, ny = -dy / c, dx / c
    mx, my = x0 + 0.5 * dx, y0 + 0.5 * dy
    cx, cy = mx + s * dc * nx, my + s * dc * ny
    th0 = math.atan2(y0 - cy, x0 - cx)
    ang = th0 + sweep * t
    return np.stack([cx + R * np.cos(ang), cy + R * np.sin(ang)], axis=-1)


def stroke_tangents(st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = sample_stroke_points(st, n_samples=9)
    v0, v1 = pts[1] - pts[0], pts[-1] - pts[-2]
    return v0 / (float(np.linalg.norm(v0)) + 1e-6), v1 / (float(np.linalg.norm(v1)) + 1e-6)


def stroke_anchors(st: np.ndarray) -> np.ndarray:
    return sample_stroke_points(st, n_samples=5)[[0, 1, 2, 4]]


def clamp_strokes(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float32).copy()
    if S.ndim == 1:
        S = S[None, :]
    if len(S) == 0:
        return S
    S[:, 4] = np.clip(S[:, 4], -2.0 * math.pi, 2.0 * math.pi)

    for i in range(len(S)):
        if abs(float(S[i, 4])) >= _CLOSED_THRESH:
            rx = float(np.clip(abs(S[i, 2]), 0.10, 0.28))
            ry = float(np.clip(abs(S[i, 3]), 0.10, 0.28))
            S[i, 0] = float(np.clip(S[i, 0], 0.16 + rx, 0.84 - rx))
            S[i, 1] = float(np.clip(S[i, 1], 0.18 + ry, 0.82 - ry))
            S[i, 2], S[i, 3] = rx, ry
            S[i, 4] = 2.0 * math.pi
        else:
            if i > 0 and S[i - 1, 7] < 0.50 and abs(float(S[i - 1, 4])) < _CLOSED_THRESH:
                end_x = float(S[i - 1, 0] + S[i - 1, 2])
                end_y = float(S[i - 1, 1] + S[i - 1, 3])
                old_x1 = float(S[i, 0] + S[i, 2])
                old_y1 = float(S[i, 1] + S[i, 3])
                S[i, 0], S[i, 1] = end_x, end_y
                S[i, 2], S[i, 3] = old_x1 - end_x, old_y1 - end_y

            S[i, 0] = float(np.clip(S[i, 0], 0.16, 0.84))
            S[i, 1] = float(np.clip(S[i, 1], 0.18, 0.82))
            x1 = float(np.clip(S[i, 0] + S[i, 2], 0.16, 0.84))
            y1 = float(np.clip(S[i, 1] + S[i, 3], 0.18, 0.82))
            S[i, 2], S[i, 3] = x1 - S[i, 0], y1 - S[i, 1]
            if abs(float(S[i, 4])) > math.pi:
                S[i, 4] = math.copysign(math.pi, float(S[i, 4]))

            for _ in range(3):
                pts = sample_stroke_points(S[i], n_samples=9)
                min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
                min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
                if min_x >= 0.14 and max_x <= 0.86 and min_y >= 0.16 and max_y <= 0.84:
                    break
                S[i, 4] *= 0.72

    S[:, 5] = np.clip(S[:, 5], 0.02, 1.00)
    S[:, 6] = np.clip(S[:, 6], 0.28, 0.96)
    S[:, 7] = np.clip(S[:, 7], 0.00, 1.00)
    S[:, 8] = np.mod(S[:, 8], 1.00)
    return S


class Glyph:
    __slots__ = ("id", "label", "strokes", "usage_frequency", "_raster", "_overlap", "_holes", "_features", "_motifs")

    def __init__(self, glyph_id: int, label: str, strokes: np.ndarray, usage_frequency: float = 1.0):
        self.id = int(glyph_id)
        self.label = label
        self.strokes = clamp_strokes(strokes)
        self.usage_frequency = max(0.05, float(usage_frequency))
        self._raster: np.ndarray | None = None
        self._overlap: float | None = None
        self._holes: tuple[int, float] | None = None
        self._features: np.ndarray | None = None
        self._motifs: tuple[int, ...] | None = None

    def invalidate(self) -> None:
        self._raster = None
        self._overlap = None
        self._holes = None
        self._features = None
        self._motifs = None

    def set_strokes(self, new_strokes: np.ndarray) -> None:
        self.strokes = clamp_strokes(new_strokes)
        self.invalidate()

    def copy(self) -> Glyph:
        return Glyph(self.id, self.label, self.strokes.copy(), self.usage_frequency)

    def __len__(self) -> int:
        return len(self.strokes)


# -----------------------------------------------------------------------------
# 3. MOTIF CODEBOOK
# -----------------------------------------------------------------------------

N_MOTIFS = 72

def readout_motifs(S: np.ndarray) -> np.ndarray:
    if len(S) == 0:
        return np.empty(0, dtype=np.int64)
    yc = np.where(np.abs(S[:, 4]) >= _CLOSED_THRESH, S[:, 1], np.clip(S[:, 1] + 0.5 * S[:, 3], 0.0, 0.999))
    z_y = np.floor(np.clip(yc, 0.0, 0.999) * 3.0).astype(np.int64)
    ang = np.arctan2(S[:, 3], S[:, 2])
    dir_b = np.floor(((ang + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int64) % 8
    curv_b = np.where(np.abs(S[:, 4]) >= _CLOSED_THRESH, 2, np.where(np.abs(S[:, 4]) > 0.35, 1, 0)).astype(np.int64)
    return (z_y * 24 + dir_b * 3 + curv_b).astype(np.int64)


def motif_inventory_counts(glyphs: Sequence[Glyph]) -> np.ndarray:
    counts = np.zeros(N_MOTIFS, dtype=np.float32)
    for g in glyphs:
        if len(g.strokes) == 0:
            continue
        if g._motifs is None:
            g._motifs = tuple(int(m) for m in readout_motifs(g.strokes))
        for m in g._motifs:
            counts[m] += g.usage_frequency
    return counts


# -----------------------------------------------------------------------------
# 4. CONTINUOUS RASTERIZER, HOLE DETECTOR & TRANSLATION-CENTERED FEATURES
# -----------------------------------------------------------------------------

_GRID_RES = 24
_GY, _GX = np.mgrid[0:_GRID_RES, 0:_GRID_RES].astype(np.float32)
_GRID_PTS = np.stack([(_GX + 0.5) / _GRID_RES, (_GY + 0.5) / _GRID_RES], axis=-1)


def render_glyph_soft(glyph: Glyph) -> np.ndarray:
    if glyph._raster is not None:
        return glyph._raster
    S = glyph.strokes
    if len(S) == 0:
        r = np.zeros((_GRID_RES, _GRID_RES), dtype=np.float32)
        glyph._raster, glyph._overlap = r, 0.0
        return r

    pts = np.stack([sample_stroke_points(S[i], n_samples=17) for i in range(len(S))], axis=0)
    A = pts[:, :-1, :]
    AB = pts[:, 1:, :] - A
    ab2 = np.sum(AB * AB, axis=-1) + 1e-8

    pa = _GRID_PTS[:, :, None, None, :] - A[None, None, :, :, :]
    t_proj = np.clip(np.sum(pa * AB[None, None, :, :, :], axis=-1) / ab2[None, None, :, :], 0.0, 1.0)
    closest = A[None, None, :, :, :] + t_proj[..., None] * AB[None, None, :, :, :]
    diff = _GRID_PTS[:, :, None, None, :] - closest
    d2_min = np.min(np.sum(diff * diff, axis=-1), axis=-1)

    sigma = 0.017 + 0.012 * S[:, 6]
    alpha = 0.96 - 0.10 * S[:, 5]
    ink = alpha[None, None, :] * np.exp(-d2_min / (2.0 * (sigma[None, None, :] ** 2)))

    canvas = np.clip(1.0 - np.prod(1.0 - ink, axis=-1), 0.0, 1.0).astype(np.float32)
    sum_ink = float(np.sum(ink))
    union_ink = float(np.sum(canvas))
    glyph._overlap = max(0.0, sum_ink - union_ink) / max(0.5, union_ink)
    glyph._raster = canvas
    return canvas


def count_closed_spaces(glyph: Glyph) -> tuple[int, float]:
    if glyph._holes is not None:
        return glyph._holes
    img = render_glyph_soft(glyph)
    solid = img > 0.26
    H, W = solid.shape
    pad = np.zeros((H + 2, W + 2), dtype=bool)
    pad[1:-1, 1:-1] = solid

    vis = np.zeros_like(pad, dtype=bool)
    q = deque([(0, 0)])
    vis[0, 0] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H + 2 and 0 <= nc < W + 2 and not vis[nr, nc] and not pad[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))

    hole_mask = (~pad[1:-1, 1:-1]) & (~vis[1:-1, 1:-1])
    n_holes, total_area = 0, 0
    seen_h = np.zeros((H, W), dtype=bool)
    for r in range(H):
        for c in range(W):
            if hole_mask[r, c] and not seen_h[r, c]:
                comp = 0
                hq = deque([(r, c)])
                seen_h[r, c] = True
                while hq:
                    cr, cc = hq.popleft()
                    comp += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and hole_mask[nr, nc] and not seen_h[nr, nc]:
                            seen_h[nr, nc] = True
                            hq.append((nr, nc))
                if comp >= 3:
                    n_holes += 1
                    total_area += comp

    res = (n_holes, total_area / float(H * W))
    glyph._holes = res
    return res


def visual_features(glyph: Glyph) -> np.ndarray:
    """
    Translation-centered perceptual descriptor:
    Centers the glyph's ink CoM at (12, 12) before 6x6 pooling so identical '||' or '|-'
    shapes placed at left vs right cannot masquerade as distinct letters!
    """
    if glyph._features is not None:
        return glyph._features
    img = render_glyph_soft(glyph)
    tot = float(np.sum(img)) + 1e-5
    cy = float(np.sum(img * _GY)) / tot
    cx = float(np.sum(img * _GX)) / tot
    dy_s, dx_s = int(round(11.5 - cy)), int(round(11.5 - cx))
    shifted = np.zeros_like(img)
    r_src = slice(max(0, -dy_s), min(_GRID_RES, _GRID_RES - dy_s))
    c_src = slice(max(0, -dx_s), min(_GRID_RES, _GRID_RES - dx_s))
    r_dst = slice(max(0, dy_s), min(_GRID_RES, _GRID_RES + dy_s))
    c_dst = slice(max(0, dx_s), min(_GRID_RES, _GRID_RES + dx_s))
    shifted[r_dst, c_dst] = img[r_src, c_src]

    p = np.pad(shifted, 1, mode="constant")
    blurred = (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + 2.0 * p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 10.0
    coarse = blurred.reshape(6, 4, 6, 4).mean(axis=(1, 3)).ravel()

    gx = np.abs(img[:, 1:] - img[:, :-1]).sum()
    gy = np.abs(img[1:, :] - img[:-1, :]).sum()
    gd1 = np.abs(img[1:, 1:] - img[:-1, :-1]).sum()
    gd2 = np.abs(img[1:, :-1] - img[:-1, 1:]).sum()
    orient = np.array([gy, gx, gd1, gd2], dtype=np.float32) / max(1e-4, gx + gy + gd1 + gd2)

    sym_v = 1.0 - float(np.mean(np.abs(shifted - shifted[:, ::-1])))
    sym_h = 1.0 - float(np.mean(np.abs(shifted - shifted[::-1, :])))
    n_holes, hole_area = count_closed_spaces(glyph)
    has_arc = float(np.mean(np.abs(glyph.strokes[:, 4]) > 0.45)) if len(glyph.strokes) else 0.0
    chained_ratio = float(np.mean(glyph.strokes[:-1, 7] < 0.50)) if len(glyph.strokes) > 1 else 0.0

    topo_vec = np.array([
        min(2.0, float(n_holes)) * 1.25,
        min(1.0, hole_area * 5.0) * 0.9,
        has_arc * 1.0,
        chained_ratio * 0.7,
        min(1.5, len(glyph.strokes) / 3.0) * 0.7,
    ], dtype=np.float32)

    feat = np.concatenate([
        coarse * 2.50,
        orient * 1.20,
        np.array([sym_v * 0.45, sym_h * 0.45], dtype=np.float32),
        topo_vec,
    ])
    glyph._features = feat
    return feat


def visual_distance(g1: Glyph, g2: Glyph) -> float:
    return float(np.linalg.norm(visual_features(g1) - visual_features(g2)))


def _frame_backbone_bonus(S: np.ndarray, ductus: DuctusProfile) -> float:
    if len(S) == 0:
        return 0.0
    is_closed = np.abs(S[:, 4]) >= _CLOSED_THRESH
    open_s = S[~is_closed]
    if len(open_s) == 0:
        return 0.0

    x0, y0, dx, dy = open_s[:, 0], open_s[:, 1], open_s[:, 2], open_s[:, 3]
    x_mid, y_mid = x0 + 0.5 * dx, y0 + 0.5 * dy

    style = ductus.frame_style
    if style == "left_spine":
        return -1.45 if np.any((np.abs(dy) >= 0.44) & (np.abs(dx) <= 0.22) & (x_mid >= 0.16) & (x_mid <= 0.40)) else 0.0
    if style == "right_spine":
        return -1.45 if np.any((np.abs(dy) >= 0.44) & (np.abs(dx) <= 0.22) & (x_mid >= 0.60) & (x_mid <= 0.84)) else 0.0
    if style == "top_roof":
        if ductus.ligature_bar > 0.40:
            touches_bar = np.any((np.abs(dy) >= 0.36) & (np.minimum(y0, y0 + dy) <= 0.22))
            return -1.45 if touches_bar else 0.0
        return -1.45 if np.any((np.abs(dx) >= 0.34) & (np.abs(dy) <= 0.14) & (y_mid >= 0.16) & (y_mid <= 0.30)) else 0.0
    if style == "baseline_runner":
        touches_base = np.any((np.abs(dy) >= 0.34) & (np.maximum(y0, y0 + dy) >= 0.76))
        return -1.25 if touches_base else 0.0
    if style == "lattice":
        return -0.45 * float(np.sum((np.abs(dx) < 0.08) | (np.abs(dy) < 0.08)))
    return 0.0


def _corridor_and_stub_cost(S: np.ndarray, ductus: DuctusProfile) -> float:
    """
    1. Wider Anti-Hugging Corridor (0.19): kills parallel close bars ('||') and double-walls ('((')!
    2. Clean-Junction Stub Penalty: kills ambiguous 1-2px overshoots.
    3. Pre-Drawn Guide Avoidance: Devanagari shirorekha & baseline runner.
    """
    n = len(S)
    cost = 0.0

    if ductus.ligature_bar > 0.40:
        for i in range(n):
            if abs(float(S[i, 4])) < _CLOSED_THRESH:
                y0, y1 = float(S[i, 1]), float(S[i, 1] + S[i, 3])
                dx, dy = abs(float(S[i, 2])), abs(float(S[i, 3]))
                if y0 < 0.24 and y1 < 0.24 and dx > 0.14 and dy < 0.09:
                    cost += 18.0
    if ductus.frame_style == "baseline_runner" and ductus.ligature_bar > 0.25:
        for i in range(n):
            if abs(float(S[i, 4])) < _CLOSED_THRESH:
                y0, y1 = float(S[i, 1]), float(S[i, 1] + S[i, 3])
                dx, dy = abs(float(S[i, 2])), abs(float(S[i, 3]))
                if y0 > 0.75 and y1 > 0.75 and dx > 0.18 and dy < 0.08:
                    cost += 10.0

    if n < 2:
        return cost

    pts_list = [sample_stroke_points(S[i], n_samples=9) for i in range(n)]
    for i in range(n):
        pi = pts_list[i]
        for j in range(i + 1, n):
            pj = pts_list[j]
            d_mat = np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1)
            d_row_min = np.min(d_mat, axis=1)
            # 4th smallest distance out of 9 samples: catches parallel bars || even at 0.18 apart!
            d_corridor = float(np.sort(d_row_min)[3])
            if d_corridor < 0.19:
                cost += 22.0 * (((0.19 - d_corridor) / 0.19) ** 2) + 3.0

            if abs(float(S[i, 4])) < 0.6 and abs(float(S[j, 4])) < 0.6:
                p, r = S[i, :2], S[i, 2:4]
                q, s = S[j, :2], S[j, 2:4]
                denom = float(r[0] * s[1] - r[1] * s[0])
                if abs(denom) > 1e-4:
                    qp = q - p
                    t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
                    u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
                    if (0.02 < t < 0.22 or 0.78 < t < 0.98) and (-0.05 < u < 1.05):
                        cost += 8.5
                    if (0.02 < u < 0.22 or 0.78 < u < 0.98) and (-0.05 < t < 1.05):
                        cost += 8.5
    return cost


def _connectivity_and_span_cost(S: np.ndarray, ductus: DuctusProfile) -> float:
    n = len(S)
    if n == 0:
        return 10.0

    pts = np.concatenate([sample_stroke_points(S[i], n_samples=7) for i in range(n)], axis=0)
    h_span = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    w_span = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    span_cost = 26.0 * (max(0.0, 0.56 - h_span) ** 2) + 12.0 * (max(0.0, 0.26 - w_span) ** 2)

    is_closed = np.abs(S[:, 4]) >= _CLOSED_THRESH
    lengths = np.where(is_closed, 2.0 * math.pi * 0.5 * (np.abs(S[:, 2]) + np.abs(S[:, 3])), np.hypot(S[:, 2], S[:, 3]))
    short_pen = 5.5 * float(np.sum(np.maximum(0.0, 0.18 - lengths) ** 2))

    # Strict 1-Connected-Component Law (forbids separated parallel '||' sticks!)
    conn_cost = 0.0
    if n >= 2:
        anc = np.stack([stroke_anchors(S[i]) for i in range(n)], axis=0)
        diff = anc[:, None, :, None, :] - anc[None, :, None, :, :]
        d_ij = np.min(np.linalg.norm(diff, axis=-1), axis=(2, 3))
        np.fill_diagonal(d_ij, 9.0)
        d_nearest = np.min(d_ij, axis=1)
        conn_cost = float(np.sum(14.0 * d_nearest + 28.0 * (d_nearest ** 2)))

        # Count connected components (touching threshold = 0.055)
        adj = d_ij < 0.055
        seen = [False] * n
        n_comp = 0
        for st_i in range(n):
            if not seen[st_i]:
                n_comp += 1
                stk = [st_i]
                seen[st_i] = True
                while stk:
                    cur = stk.pop()
                    for nxt in range(n):
                        if adj[cur, nxt] and not seen[nxt]:
                            seen[nxt] = True
                            stk.append(nxt)
        conn_cost += 14.0 * max(0, n_comp - 1)

    y_min, y_max = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    frame_cost = 20.0 * (((y_min - 0.18) ** 2) + ((y_max - 0.82) ** 2))
    if ductus.ligature_bar > 0.40:
        frame_cost += 12.0 * ((y_min - 0.18) ** 2)

    return span_cost + short_pen + conn_cost + frame_cost + _frame_backbone_bonus(S, ductus) + _corridor_and_stub_cost(S, ductus)


def visual_legibility_prior(glyph: Glyph, medium: MediumType) -> float:
    img = render_glyph_soft(glyph)
    ink_mass = float(np.mean(img))
    target_mass = 0.15 if medium == "clay" else 0.125
    mass_cost = 11.0 * ((ink_mass - target_mass) ** 2)
    overlap_cost = 20.0 * ((glyph._overlap or 0.0) ** 1.4)

    n_holes, _ = count_closed_spaces(glyph)
    loop_overload = 2.5 * max(0, n_holes - 1) if medium != "clay" else 0.0

    ys, xs = np.nonzero(img > 0.22)
    spread_bonus = 2.2 * min(0.22, min(float(np.std(xs / _GRID_RES)), float(np.std(ys / _GRID_RES)))) if len(xs) > 4 else 0.0

    gx = float(np.abs(img[:, 1:] - img[:, :-1]).sum())
    gy = float(np.abs(img[1:, :] - img[:-1, :]).sum())
    gd = float(np.abs(img[1:, 1:] - img[:-1, :-1]).sum() + np.abs(img[1:, :-1] - img[:-1, 1:]).sum())
    cardinal_bonus = 0.55 * ((gx + gy) / max(1e-4, gx + gy + gd))

    return mass_cost + overlap_cost + loop_overload - spread_bonus - cardinal_bonus


# -----------------------------------------------------------------------------
# 5. STROKE EFFORT (SHARP 45° WELL FOR STONE + HAND BIOMECHANICS)
# -----------------------------------------------------------------------------

def stroke_effort(S: np.ndarray, medium: MediumType, ductus: DuctusProfile) -> float:
    if len(S) == 0:
        return 10.0
    spec = MEDIUM_SPECS[medium]

    dx, dy, sweep = S[:, 2], S[:, 3], S[:, 4]
    is_closed = np.abs(sweep) >= _CLOSED_THRESH
    lengths = np.where(is_closed, 2.0 * math.pi * 0.5 * (np.abs(dx) + np.abs(dy)), np.hypot(dx, dy))
    speed, intensity = S[:, 5], S[:, 6]
    lifts = S[:-1, 7] if len(S) > 1 else np.empty(0, dtype=np.float32)

    e_drag = spec.drag_cost * float(np.sum(lengths * (0.4 + 0.6 * speed)))
    e_time = spec.time_pressure * float(np.sum((0.3 + lengths) / (speed + 0.25)))
    norm_curv = np.abs(sweep) / math.pi
    e_curve = spec.curve_cost * float(np.sum((norm_curv ** 1.6) * (0.3 + lengths)))

    radii = 0.5 * (np.abs(dx) + np.abs(dy))
    e_closure = float(np.sum((1.10 + 5.50 * radii + 1.10 * speed) * is_closed))

    angles = np.arctan2(dy, dx)
    open_m = ~is_closed
    e_dir = 0.0
    if np.any(open_m):
        e_dir = spec.dir_cost * float(np.sum(lengths[open_m] * 0.5 * (1.0 - np.cos(angles[open_m] - spec.preferred_angle))))

    e_press = spec.pressure_cost * float(np.sum(intensity ** 2))
    e_speed = spec.speed_penalty * float(np.sum(speed ** 2))

    e_lift = 0.0
    e_smooth_joint = 0.0
    if len(S) > 1:
        ends = np.where(is_closed[:-1, None], S[:-1, :2], S[:-1, :2] + S[:-1, 2:4])
        starts = S[1:, :2]
        jump_d = np.linalg.norm(starts - ends, axis=-1)
        e_lift = spec.lift_cost * float(np.sum(lifts * (0.3 + jump_d)))

        if medium in ("papyrus", "paper"):
            for k in range(len(S) - 1):
                if lifts[k] < 0.50 and (not is_closed[k]) and (not is_closed[k + 1]):
                    _, t_end = stroke_tangents(S[k])
                    t_start, _ = stroke_tangents(S[k + 1])
                    e_smooth_joint -= 0.45 * max(0.0, float(np.dot(t_end, t_start)))

    nib_rad = ductus.nib_angle * math.pi
    upstroke_drag = np.where(is_closed, 0.25, np.maximum(0.0, -np.sin(angles)) * (0.5 + 0.5 * np.abs(np.cos(angles - nib_rad))))
    e_nib = spec.nib_anisotropy * float(np.sum(lengths * upstroke_drag))

    e_snap = 0.0
    if spec.wedge_snap > 0.0:
        feats = np.stack([dx, dy, sweep, speed, intensity], axis=-1)
        d_w = np.min(np.linalg.norm(feats[:, None, :] - _ASSYRIC_WEDGES[None, :, :], axis=-1), axis=1)
        e_snap += spec.wedge_snap * float(np.sum(d_w))
    if spec.angle_snap > 0.0:
        open_str = open_m & (np.abs(sweep) < 0.35)
        if np.any(open_str):
            # sin(4 * theta)^2 vanishes ONLY at exact 45-degree multiples (0°, 45°, 90°, 135°)!
            e_snap += spec.angle_snap * float(np.sum((np.sin(4.0 * (angles[open_str] - ductus.slant)) ** 2) * (0.4 + lengths[open_str])))

    vert_m = open_m & (np.abs(dy) > np.abs(dx))
    e_slant = 0.0
    if np.any(vert_m):
        stem_ang = np.arctan2(np.abs(dy[vert_m]), dx[vert_m] * np.sign(dy[vert_m] + 1e-6)) - math.pi / 2.0
        e_slant = 1.80 * float(np.sum((stem_ang - ductus.slant) ** 2))

    e_ductus = (
        4.20 * float(np.sum((speed - ductus.mean_speed) ** 2))
        + 5.50 * float(np.sum((intensity - ductus.mean_intensity) ** 2))
        + 2.40 * float(np.sum((S[:, 8] - ductus.nib_angle) ** 2))
    )

    e_topo = _connectivity_and_span_cost(S, ductus)
    target_n = 4.0 if medium == "clay" else 2.6
    e_count = 0.55 * ((len(S) - target_n) ** 2)

    return e_drag + e_time + e_curve + e_closure + e_dir + e_press + e_speed + e_lift + e_smooth_joint + e_nib + e_snap + e_slant + e_ductus + e_topo + e_count


def glyph_energy(
    glyph: Glyph,
    all_glyphs: Sequence[Glyph],
    medium: MediumType,
    ductus: DuctusProfile,
    inv_counts: np.ndarray | None = None,
    lam_conf: float = 9.5,
    lam_inv: float = 2.40,
) -> float:
    e_mot = (0.65 + 0.35 * math.log1p(glyph.usage_frequency)) * stroke_effort(glyph.strokes, medium, ductus)
    e_leg = visual_legibility_prior(glyph, medium)

    e_inv = 0.0
    if inv_counts is not None and len(glyph.strokes) > 0:
        motifs = readout_motifs(glyph.strokes)
        tot = float(np.sum(inv_counts)) + 1.0
        shares = inv_counts[motifs] / tot
        e_inv = lam_inv * float(np.sum(-np.log(shares + 0.015)))

    dists = []
    e_sum = 0.0
    sigma_vis = 1.70
    for other in all_glyphs:
        if other is glyph or other.id == glyph.id:
            continue
        dv = visual_distance(glyph, other)
        dists.append(dv)
        e_sum += other.usage_frequency * math.exp(-((dv / sigma_vis) ** 2))

    d_min = min(dists) if dists else 9.0
    e_nearest = 18.0 * math.exp(-((d_min / 1.55) ** 2)) + (24.0 * max(0.0, 1.95 - d_min))

    return e_mot + e_leg + e_inv + lam_conf * (e_sum / max(3.0, math.sqrt(len(all_glyphs)))) + e_nearest


# -----------------------------------------------------------------------------
# 6. BEST-OF-K TOURNAMENT, ASSIMILATION & ROUND-ROBIN ANNEALING
# -----------------------------------------------------------------------------

def adapt_glyph_to_ductus(glyph: Glyph, medium: MediumType, ductus: DuctusProfile, strength: float = 0.85) -> Glyph:
    S = glyph.strokes.copy()
    if len(S) == 0:
        return glyph.copy()
    a = float(np.clip(strength, 0.0, 1.0))
    S[:, 5] = (1.0 - a) * S[:, 5] + a * ductus.mean_speed
    S[:, 6] = (1.0 - a) * S[:, 6] + a * ductus.mean_intensity
    S[:, 8] = (1.0 - a) * S[:, 8] + a * ductus.nib_angle

    if medium in ("papyrus", "paper"):
        for i in range(len(S)):
            if abs(float(S[i, 4])) < _CLOSED_THRESH and S[i, 3] < -0.15:
                S[i, 0] += S[i, 2]; S[i, 1] += S[i, 3]
                S[i, 2] = -S[i, 2]; S[i, 3] = -S[i, 3]; S[i, 4] = -S[i, 4]

    if medium == "clay":
        for i in range(len(S)):
            if abs(float(S[i, 4])) >= _CLOSED_THRESH:
                rx = abs(float(S[i, 2]))
                S[i, 0] -= rx
                S[i, 2], S[i, 3] = 2.0 * rx, 0.0
            S[i, 4] = 0.0
        feats = np.stack([S[:, 2], S[:, 3], S[:, 4], S[:, 5], S[:, 6]], axis=-1)
        d = np.linalg.norm(feats[:, None, :] - _ASSYRIC_WEDGES[None, :, :], axis=-1)
        nearest = _ASSYRIC_WEDGES[np.argmin(d, axis=1)]
        S[:, 2:7] = (1.0 - a) * S[:, 2:7] + a * nearest
    elif medium == "stone":
        new_rows = []
        for i in range(len(S)):
            sw = float(S[i, 4])
            if abs(sw) >= _CLOSED_THRESH:
                cx, cy, rx, ry = float(S[i, 0]), float(S[i, 1]), abs(float(S[i, 2])), abs(float(S[i, 3]))
                new_rows.append([cx, cy - ry, -rx, ry, 0.0, ductus.mean_speed, ductus.mean_intensity, 0.0, ductus.nib_angle])
                new_rows.append([cx, cy - ry, rx, ry, 0.0, ductus.mean_speed, ductus.mean_intensity, 1.0, ductus.nib_angle])
                new_rows.append([cx + rx, cy, -2.0 * rx, 0.0, 0.0, ductus.mean_speed, ductus.mean_intensity, 1.0, ductus.nib_angle])
            elif abs(sw) >= 0.40 * math.pi:
                # Convert curved crescents/bows (MOON, BOW, WATER) into crisp 2-segment '<' / '>' angular elbows!
                pts = sample_stroke_points(S[i], n_samples=5)
                p0, pm, p1 = pts[0], pts[2], pts[4]
                new_rows.append([float(p0[0]), float(p0[1]), float(pm[0] - p0[0]), float(pm[1] - p0[1]), 0.0, ductus.mean_speed, ductus.mean_intensity, 0.0, ductus.nib_angle])
                new_rows.append([float(pm[0]), float(pm[1]), float(p1[0] - pm[0]), float(p1[1] - pm[1]), 0.0, ductus.mean_speed, ductus.mean_intensity, 1.0, ductus.nib_angle])
            else:
                row = S[i].copy()
                row[4] = 0.0
                if row[3] < -0.10:
                    row[0] += row[2]; row[1] += row[3]; row[2] = -row[2]; row[3] = -row[3]
                # Snap to nearest 45° angle
                L = max(0.22, math.hypot(float(row[2]), float(row[3])))
                ang = round(math.atan2(float(row[3]), float(row[2])) / (math.pi / 4.0)) * (math.pi / 4.0)
                row[2], row[3] = L * math.cos(ang), L * math.sin(ang)
                new_rows.append(row.tolist())
        S = np.array(new_rows[:4], dtype=np.float32)

    out = glyph.copy()
    out.set_strokes(S)
    return out


def _propose_single_glyph_edit(
    g: Glyph, medium: MediumType, ductus: DuctusProfile, rng: np.random.Generator, plasticity: float
) -> tuple[np.ndarray, str]:
    S = g.strokes.copy()
    min_st = MEDIUM_SPECS[medium].min_strokes
    roll = rng.random()

    # 1. Symmetric oval / semicircle / straight transitions (papyrus & paper ONLY)
    if roll < 0.20 and medium in ("papyrus", "paper") and len(S) >= 1:
        k = int(rng.integers(len(S)))
        if abs(float(S[k, 4])) >= _CLOSED_THRESH:
            cx, cy = float(S[k, 0]), float(S[k, 1])
            rx, ry = abs(float(S[k, 2])), abs(float(S[k, 3]))
            new_sw = float(rng.choice([-math.pi, -0.60 * math.pi, 0.0, 0.60 * math.pi, math.pi]))
            if rng.random() < 0.5:
                S[k, :5] = [cx, cy - ry, 0.0, 2.0 * ry, new_sw]
            else:
                S[k, :5] = [cx - rx, cy, 2.0 * rx, 0.0, new_sw]
            return S, "open_oval"
        elif rng.random() < 0.22:
            cx = float(S[k, 0] + 0.5 * S[k, 2])
            cy = float(S[k, 1] + 0.5 * S[k, 3])
            rx, ry = float(rng.uniform(0.11, 0.18)), float(rng.uniform(0.11, 0.18))
            S[k, :5] = [cx, cy, rx, ry, 2.0 * math.pi]
            S[k, 7] = 1.0
            return S, "close_oval"
        else:
            S[k, 4] = float(rng.choice([-math.pi, -0.55 * math.pi, 0.0, 0.0, 0.55 * math.pi, math.pi]))
            return S, "arc_bend"

    # 2. Smart Connectivity & Corner-Snap Repair
    if roll < 0.42 and len(S) >= 2:
        k = int(rng.integers(len(S) - 1))
        if abs(float(S[k, 4])) < _CLOSED_THRESH and abs(float(S[k + 1, 4])) < _CLOSED_THRESH:
            if medium in ("papyrus", "paper") and rng.random() < 0.65:
                S[k, 7] = 0.0
                return S, "chain_join"
            else:
                S[k, 7] = 1.0
                ancs_k = stroke_anchors(S[k])
                p0_n, p1_n = S[k + 1, :2], S[k + 1, :2] + S[k + 1, 2:4]
                d0 = np.linalg.norm(ancs_k - p0_n[None, :], axis=-1)
                d1 = np.linalg.norm(ancs_k - p1_n[None, :], axis=-1)
                if float(np.min(d0)) <= float(np.min(d1)):
                    anchor = ancs_k[int(np.argmin(d0))]
                    new_vec = p1_n - anchor
                    L = float(np.linalg.norm(new_vec))
                    if L > 0.18:
                        if medium == "stone":
                            ang = round(math.atan2(float(new_vec[1]), float(new_vec[0])) / (math.pi / 4.0)) * (math.pi / 4.0)
                            S[k + 1, :2] = anchor
                            S[k + 1, 2:4] = [L * math.cos(ang), L * math.sin(ang)]
                        else:
                            S[k + 1, :2] = anchor
                            S[k + 1, 2:4] = new_vec
                else:
                    anchor = ancs_k[int(np.argmin(d1))]
                    new_vec = anchor - p0_n
                    L = float(np.linalg.norm(new_vec))
                    if L > 0.18:
                        if medium == "stone":
                            ang = round(math.atan2(float(new_vec[1]), float(new_vec[0])) / (math.pi / 4.0)) * (math.pi / 4.0)
                            S[k + 1, :2] = [float(anchor[0]) - L * math.cos(ang), float(anchor[1]) - L * math.sin(ang)]
                            S[k + 1, 2:4] = [L * math.cos(ang), L * math.sin(ang)]
                        else:
                            S[k + 1, 2:4] = new_vec
                return S, "vertex_snap"

    # 3. Add connected/chained branch OR prune redundant hugging stroke
    if roll < 0.58:
        if len(S) > min_st and rng.random() < 0.45:
            drop_k = int(rng.integers(len(S)))
            return np.delete(S, drop_k, axis=0), "erode"
        if len(S) < 4 or (medium == "clay" and len(S) < 5):
            base_k = len(S) - 1 if (medium in ("papyrus", "paper") and rng.random() < 0.7) else int(rng.integers(len(S)))
            ancs = stroke_anchors(S[base_k])
            anch = ancs[-1] if (base_k == len(S) - 1 and abs(float(S[base_k, 4])) < _CLOSED_THRESH) else ancs[int(rng.integers(len(ancs)))]
            if medium == "clay":
                w = _ASSYRIC_WEDGES[int(rng.integers(len(_ASSYRIC_WEDGES)))]
                row = np.array([[anch[0], anch[1], w[0], w[1], 0.0, w[3], w[4], 1.0, ductus.nib_angle]], dtype=np.float32)
            elif medium in ("papyrus", "paper") and rng.random() < 0.22:
                rx, ry = float(rng.uniform(0.11, 0.16)), float(rng.uniform(0.11, 0.16))
                cx = float(anch[0] + (rx if anch[0] < 0.5 else -rx))
                row = np.array([[cx, float(anch[1]), rx, ry, 2.0 * math.pi, ductus.mean_speed, ductus.mean_intensity, 1.0, ductus.nib_angle]], dtype=np.float32)
            else:
                pref = MEDIUM_SPECS[medium].preferred_angle
                ang = float(rng.choice(_DIR_ANGLES)) if medium == "stone" else float(rng.choice([pref, pref - 0.25 * math.pi, pref + 0.25 * math.pi, 0.5 * math.pi, 0.0]))
                L = float(rng.uniform(0.24, 0.44))
                sw = 0.0 if medium in ("clay", "stone") else float(rng.choice([0.0, 0.0, 0.60 * math.pi, -0.60 * math.pi]))
                if base_k == len(S) - 1 and abs(float(S[base_k, 4])) < _CLOSED_THRESH and medium in ("papyrus", "paper"):
                    S[base_k, 7] = 0.0
                row = np.array([[
                    anch[0], anch[1], L * math.cos(ang), L * math.sin(ang),
                    sw, ductus.mean_speed, ductus.mean_intensity, 1.0, ductus.nib_angle,
                ]], dtype=np.float32)
            return np.vstack([S, row]), "add_branch"

    # 4. Full-box Vertical Normalization
    if roll < 0.72 and len(S) >= 1 and medium != "clay":
        pts = np.concatenate([sample_stroke_points(S[i], n_samples=7) for i in range(len(S))], axis=0)
        y_lo, y_hi = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
        if y_hi - y_lo > 0.14:
            sy = min(2.0, 0.64 / (y_hi - y_lo))
            for i in range(len(S)):
                S[i, 1] = 0.18 + (S[i, 1] - y_lo) * sy
                S[i, 3] *= sy
        return S, "scale_to_frame"

    # 5. Exact 45° Quantized Snap (Stone/Clay) or Soft Frame Alignment (Papyrus/Paper)
    if roll < 0.86 and len(S) >= 1:
        k = int(rng.integers(len(S)))
        if abs(float(S[k, 4])) < _CLOSED_THRESH:
            ang = math.atan2(float(S[k, 3]), float(S[k, 2]))
            L = max(0.22, math.hypot(float(S[k, 2]), float(S[k, 3])))
            step = math.pi / 4.0 if medium in ("clay", "stone") else math.pi / 2.0
            target_ang = round((ang - ductus.slant) / step) * step + ductus.slant
            blend = 1.0 if medium == "stone" else 0.65
            new_ang = (1.0 - blend) * ang + blend * target_ang
            S[k, 2], S[k, 3] = L * math.cos(new_ang), L * math.sin(new_ang)
            if medium in ("clay", "stone"):
                S[k, 4] = 0.0
        return S, "refine_frame"

    # 6. Local geometric / surface drift (preserves exact 45° angles on stone!)
    k = int(rng.integers(len(S)))
    S[k, :2] += rng.normal(0, 0.04 * plasticity, size=2).astype(np.float32)
    if medium == "stone":
        ang = round(math.atan2(float(S[k, 3]), float(S[k, 2])) / (math.pi / 4.0)) * (math.pi / 4.0)
        L = max(0.20, math.hypot(float(S[k, 2]), float(S[k, 3])) + float(rng.normal(0, 0.06 * plasticity)))
        S[k, 2], S[k, 3], S[k, 4] = L * math.cos(ang), L * math.sin(ang), 0.0
    else:
        S[k, 2:4] += rng.normal(0, 0.070 * plasticity, size=2).astype(np.float32)
        if abs(float(S[k, 4])) < _CLOSED_THRESH:
            if medium in ("papyrus", "paper"):
                S[k, 4] += float(rng.normal(0, 0.28 * plasticity))
            else:
                S[k, 4] = 0.0
    S[k, 5] += 0.45 * (ductus.mean_speed - S[k, 5])
    S[k, 6] += 0.55 * (ductus.mean_intensity - S[k, 6])
    S[k, 8] = ductus.nib_angle
    if medium == "clay":
        feats = np.array([[S[k, 2], S[k, 3], S[k, 4], S[k, 5], S[k, 6]]], dtype=np.float32)
        nearest = _ASSYRIC_WEDGES[int(np.argmin(np.linalg.norm(feats - _ASSYRIC_WEDGES, axis=-1)))]
        S[k, 2:7] = 0.35 * S[k, 2:7] + 0.65 * nearest
    return S, "drift"


def differentiate_glyph(
    seed_glyph: Glyph,
    existing_glyphs: Sequence[Glyph],
    medium: MediumType,
    ductus: DuctusProfile,
    rng: np.random.Generator,
    k_candidates: int = 16,
) -> Glyph:
    inv_counts = motif_inventory_counts(existing_glyphs)
    cands: list[tuple[float, Glyph]] = []
    for _ in range(k_candidates):
        cand = adapt_glyph_to_ductus(seed_glyph, medium, ductus, strength=0.88)
        S = cand.strokes.copy()
        if len(S) > 3:
            S = S[:3]
        ancs = stroke_anchors(S[-1])
        anch = ancs[-1] if abs(float(S[-1, 4])) < _CLOSED_THRESH else ancs[int(rng.integers(len(ancs)))]
        if medium in ("papyrus", "paper") and rng.random() < 0.25:
            rx, ry = float(rng.uniform(0.11, 0.17)), float(rng.uniform(0.11, 0.17))
            cx = float(anch[0] + (rx if anch[0] < 0.5 else -rx))
            extra = np.array([[cx, float(anch[1]), rx, ry, 2.0 * math.pi, ductus.mean_speed, ductus.mean_intensity, 1.0, ductus.nib_angle]], dtype=np.float32)
        else:
            pref = MEDIUM_SPECS[medium].preferred_angle
            ang = float(rng.choice(_DIR_ANGLES)) if medium == "stone" else float(rng.choice([pref, pref - 0.25 * math.pi, pref + 0.25 * math.pi, 0.5 * math.pi]))
            L = float(rng.uniform(0.28, 0.44))
            sw = 0.0 if medium in ("clay", "stone") else float(rng.choice([0.0, 0.0, math.pi, -0.70 * math.pi]))
            if abs(float(S[-1, 4])) < _CLOSED_THRESH and medium in ("papyrus", "paper"):
                S[-1, 7] = 0.0
            extra = np.array([[
                anch[0], anch[1], L * math.cos(ang), L * math.sin(ang),
                sw, ductus.mean_speed, ductus.mean_intensity, 1.0, ductus.nib_angle,
            ]], dtype=np.float32)
        cand.set_strokes(np.vstack([S, extra]))
        e_val = glyph_energy(cand, existing_glyphs, medium, ductus, inv_counts)
        cands.append((e_val, cand))

    cands.sort(key=lambda x: x[0])
    top_k = cands[:min(3, len(cands))]
    vals = np.array([e for e, _ in top_k], dtype=np.float64)
    probs = np.exp(-(vals - vals.min()) / 0.25)
    probs /= probs.sum()
    return top_k[int(rng.choice(len(top_k), p=probs))][1]


def script_change_step(
    glyphs: list[Glyph],
    ductus: DuctusProfile,
    medium: MediumType,
    rng: np.random.Generator,
    conservativeness: float = 0.25,
    T: float = 0.16,
    k_proposals: int = 1,
    target_glyph: Glyph | None = None,
) -> dict:
    if not glyphs:
        return {"accepted": False, "kind": "none"}

    plasticity = float(np.clip(1.0 - 0.88 * conservativeness, 0.08, 1.0))
    eff_T = max(0.006, T * plasticity)
    inv_counts = motif_inventory_counts(glyphs)
    roll = rng.random()

    if target_glyph is None and roll < 0.10 and k_proposals == 1:
        old_ductus = ductus.copy()
        old_strokes = [g.strokes.copy() for g in glyphs]
        e0 = sum(glyph_energy(g, glyphs, medium, ductus, inv_counts) for g in glyphs)

        ductus.nib_angle = float(np.clip(ductus.nib_angle + rng.normal(0, 0.04 * plasticity), 0.0, 0.95))
        spd_lo = 0.50 if medium == "paper" else (0.28 if medium == "papyrus" else 0.04)
        ductus.mean_speed = float(np.clip(ductus.mean_speed + rng.normal(0, 0.05 * plasticity), spd_lo, 0.92))
        int_lo, int_hi = (0.76, 0.94) if medium == "clay" else (0.40, 0.60)
        ductus.mean_intensity = float(np.clip(ductus.mean_intensity + rng.normal(0, 0.04 * plasticity), int_lo, int_hi))
        for g in glyphs:
            S = g.strokes.copy()
            S[:, 5] += 0.55 * (ductus.mean_speed - old_ductus.mean_speed)
            S[:, 6] += 0.55 * (ductus.mean_intensity - old_ductus.mean_intensity)
            S[:, 8] = ductus.nib_angle
            g.set_strokes(S)

        e1 = sum(glyph_energy(g, glyphs, medium, ductus, inv_counts) for g in glyphs)
        dE = e1 - e0
        if dE <= 0.0 or rng.random() < math.exp(-dE / eff_T):
            return {"accepted": True, "kind": "ductus_shift", "dE": dE}
        ductus.nib_angle, ductus.mean_speed, ductus.mean_intensity = old_ductus.nib_angle, old_ductus.mean_speed, old_ductus.mean_intensity
        for g, old_s in zip(glyphs, old_strokes):
            g.set_strokes(old_s)
        return {"accepted": False, "kind": "ductus_shift", "dE": dE}

    if target_glyph is None and roll < 0.32 and k_proposals == 1:
        active_m = np.flatnonzero(inv_counts > 0)
        if len(active_m) == 0:
            return {"accepted": False, "kind": "none"}
        target_m = int(rng.choice(active_m, p=inv_counts[active_m] / inv_counts[active_m].sum()))
        affected = []
        for g in glyphs:
            idx = np.flatnonzero(readout_motifs(g.strokes) == target_m)
            if len(idx) > 0:
                affected.append((g, idx, g.strokes.copy()))
        if not affected:
            return {"accepted": False, "kind": "none"}

        e0 = sum(glyph_energy(g, glyphs, medium, ductus, inv_counts) for g, _, _ in affected)
        delta_vec = np.array([
            rng.normal(0, 0.025 * plasticity), rng.normal(0, 0.025 * plasticity),
            0.0 if medium == "stone" else rng.normal(0, 0.05 * plasticity),
            0.0 if medium == "stone" else rng.normal(0, 0.05 * plasticity),
            0.0 if medium in ("clay", "stone") else rng.normal(0, 0.14 * plasticity),
            rng.normal(0, 0.03 * plasticity),
            rng.normal(0, 0.03 * plasticity), 0.0, 0.0,
        ], dtype=np.float32)

        for g, idx, old_s in affected:
            S = old_s.copy()
            S[idx] += delta_vec[None, :]
            if medium == "clay":
                feats = np.stack([S[idx, 2], S[idx, 3], S[idx, 4], S[idx, 5], S[idx, 6]], axis=-1)
                nearest = _ASSYRIC_WEDGES[np.argmin(np.linalg.norm(feats[:, None, :] - _ASSYRIC_WEDGES[None, :, :], axis=-1), axis=1)]
                S[idx, 2:7] = 0.45 * S[idx, 2:7] + 0.55 * nearest
            elif medium == "stone":
                S[:, 4] = 0.0
            g.set_strokes(S)

        e1 = sum(glyph_energy(g, glyphs, medium, ductus, inv_counts) for g, _, _ in affected)
        dE = e1 - e0
        if dE <= 0.0 or rng.random() < math.exp(-dE / eff_T):
            return {"accepted": True, "kind": "motif_shift", "dE": dE}
        for g, _, old_s in affected:
            g.set_strokes(old_s)
        return {"accepted": False, "kind": "motif_shift", "dE": dE}

    if target_glyph is not None:
        g = target_glyph
    else:
        weights = np.array([g.usage_frequency for g in glyphs], dtype=np.float64)
        g = glyphs[int(rng.choice(len(glyphs), p=weights / weights.sum()))]

    old_s = g.strokes.copy()
    e0 = glyph_energy(g, glyphs, medium, ductus, inv_counts)

    best_e, best_s, best_kind = 1e9, old_s, "none"
    for _ in range(max(1, k_proposals)):
        cand_s, kind = _propose_single_glyph_edit(g, medium, ductus, rng, plasticity)
        g.set_strokes(cand_s)
        e_cand = glyph_energy(g, glyphs, medium, ductus, inv_counts)
        if e_cand < best_e:
            best_e, best_s, best_kind = e_cand, g.strokes.copy(), kind

    dE = best_e - e0
    if dE <= 0.0 or rng.random() < math.exp(-dE / eff_T):
        g.set_strokes(best_s)
        return {"accepted": True, "kind": best_kind, "glyph": g.label, "dE": dE}

    g.set_strokes(old_s)
    return {"accepted": False, "kind": best_kind, "glyph": g.label, "dE": dE}


def codify_script(
    glyphs: Sequence[Glyph],
    medium: MediumType,
    ductus: DuctusProfile,
    rng: np.random.Generator | None = None,
    sweeps: int = 16,
) -> None:
    if rng is None:
        rng = np.random.default_rng(7)
    g_list = list(glyphs)
    for sw in range(sweeps):
        frac = sw / max(1, sweeps - 1)
        T_anneal = 0.08 * (1.0 - frac) + 0.004 * frac
        for g in g_list:
            script_change_step(
                g_list, ductus, medium, rng,
                conservativeness=0.08, T=T_anneal, k_proposals=8, target_glyph=g,
            )


# -----------------------------------------------------------------------------
# 7. SMOOTH BROAD-NIB CALLIGRAPHIC & CONTINUOUS-CHAIN SVG RENDERER
# -----------------------------------------------------------------------------

def _render_polyline_ribbon(
    pts: np.ndarray, is_closed: bool, intensity: float, speed: float,
    nib_angle: float, ox: float, oy: float, size: float, medium: MediumType, color: str
) -> str:
    bx = ox + pts[:, 0] * size
    by = oy + pts[:, 1] * size

    tx = np.empty_like(bx)
    ty = np.empty_like(by)
    if is_closed:
        tx = np.roll(bx, -1) - np.roll(bx, 1)
        ty = np.roll(by, -1) - np.roll(by, 1)
    else:
        tx[1:-1] = bx[2:] - bx[:-2]
        ty[1:-1] = by[2:] - by[:-2]
        tx[0], ty[0] = bx[1] - bx[0], by[1] - by[0]
        tx[-1], ty[-1] = bx[-1] - bx[-2], by[-1] - by[-2]

    norm = np.hypot(tx, ty)
    if float(np.max(norm)) < 0.8:
        r = max(1.3, (0.024 + 0.018 * intensity) * size)
        return f'<circle cx="{bx[0]:.1f}" cy="{by[0]:.1f}" r="{r:.1f}" fill="{color}" />'

    norm = np.maximum(norm, 1e-4)
    ux, uy = tx / norm, ty / norm
    nx, ny = -uy, ux

    nib_rad = nib_angle * math.pi
    stroke_angles = np.arctan2(ty, tx)
    t_norm = np.linspace(0.0, 1.0, len(bx), dtype=np.float32)

    if medium == "stone":
        base_w = (0.020 + 0.016 * intensity) * size
        flare = 1.0 if is_closed else (1.0 + 0.24 * ((2.0 * t_norm - 1.0) ** 4))
        half_w = base_w * flare
    else:
        aniso = 0.34 + 0.66 * np.abs(np.sin(stroke_angles - nib_rad))
        taper = 1.0 if is_closed else (1.0 - 0.16 * speed * (t_norm ** 2))
        half_w = (0.013 + 0.026 * intensity) * size * aniso * taper

    lx, ly = bx + nx * half_w, by + ny * half_w
    rx, ry = bx - nx * half_w, by - ny * half_w

    if is_closed:
        outer = " ".join(f"{lx[k]:.1f},{ly[k]:.1f}" for k in range(len(bx) - 1))
        inner = " ".join(f"{rx[k]:.1f},{ry[k]:.1f}" for k in range(len(bx) - 2, -1, -1))
        return f'<path d="M {outer} Z M {inner} Z" fill="{color}" fill-rule="evenodd" />'

    poly_pts = [(lx[k], ly[k]) for k in range(len(bx))] + [(rx[k], ry[k]) for k in range(len(bx) - 1, -1, -1)]
    pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly_pts)
    return f'<polygon points="{pts_str}" fill="{color}" />'


def glyph_to_svg_elements(glyph: Glyph, ox: float, oy: float, size: float, medium: MediumType, color: str = "#1a1816") -> list[str]:
    elems: list[str] = []
    S = glyph.strokes
    i = 0
    while i < len(S):
        st = S[i]
        x0, y0, dx, dy, sweep, speed, intensity, lift, nib = [float(v) for v in st]

        if medium == "clay" and speed < 0.25 and abs(sweep) < _CLOSED_THRESH:
            px0, py0 = ox + x0 * size, oy + y0 * size
            px1, py1 = ox + (x0 + dx) * size, oy + (y0 + dy) * size
            L = math.hypot(px1 - px0, py1 - py0) + 1e-4
            ux, uy = (px1 - px0) / L, (py1 - py0) / L
            nx, ny = -uy, ux
            head_w = (0.044 + 0.038 * intensity) * size
            tip_len = max(L, 0.28 * size)
            tx, ty = px0 + ux * tip_len, py0 + uy * tip_len
            p_l = (px0 + nx * head_w, py0 + ny * head_w)
            p_r = (px0 - nx * head_w, py0 - ny * head_w)
            hx, hy = px0 + ux * (0.16 * tip_len), py0 + uy * (0.16 * tip_len)
            elems.append(
                f'<polygon points="{p_l[0]:.1f},{p_l[1]:.1f} {hx:.1f},{hy:.1f} '
                f'{p_r[0]:.1f},{p_r[1]:.1f} {tx:.1f},{ty:.1f}" fill="{color}" />'
            )
            i += 1
        elif abs(sweep) >= _CLOSED_THRESH:
            pts = sample_stroke_points(st, n_samples=28)
            elems.append(_render_polyline_ribbon(pts, True, intensity, speed, nib, ox, oy, size, medium, color))
            i += 1
        else:
            chain_pts = [sample_stroke_points(st, n_samples=22 if abs(sweep) > 0.4 else 10)]
            j = i
            while j + 1 < len(S) and S[j, 7] < 0.50 and abs(float(S[j + 1, 4])) < _CLOSED_THRESH:
                nxt = S[j + 1]
                pts_n = sample_stroke_points(nxt, n_samples=22 if abs(float(nxt[4])) > 0.4 else 10)
                chain_pts.append(pts_n[1:])
                j += 1
            merged = np.concatenate(chain_pts, axis=0)
            elems.append(_render_polyline_ribbon(merged, False, intensity, speed, nib, ox, oy, size, medium, color))
            i = j + 1
    return elems


# -----------------------------------------------------------------------------
# 8. 24-SYMBOL DIVERSE PROTO-PICTOGRAM SEEDS
# -----------------------------------------------------------------------------

def make_proto_pictograms() -> list[Glyph]:
    pi = math.pi
    def mk(gid, lbl, freq, rows):
        arr = np.array([[r[0], r[1], r[2], r[3], r[4], 0.35, 0.50, 1.0, 0.22] for r in rows], dtype=np.float32)
        return Glyph(gid, lbl, arr, usage_frequency=freq)

    return [
        mk(0,  "SUN",      2.4, [[0.50,0.50, 0.26,0.26, 2*pi], [0.49,0.49, 0.02,0.02, 0.0]]),
        mk(1,  "WATER",    3.2, [[0.18,0.34, 0.64,0.00, 0.8*pi], [0.18,0.66, 0.64,0.00, -0.8*pi]]),
        mk(2,  "OX",       2.6, [[0.24,0.22, 0.52,0.00, -1.05*pi], [0.50,0.64, 0.16,0.16, 2*pi]]),
        mk(3,  "PERSON",   3.4, [[0.50,0.28, 0.12,0.12, 2*pi], [0.50,0.40, 0.00,0.42, 0.0], [0.24,0.52, 0.52,0.0, 0.0]]),
        mk(4,  "HAND",     2.8, [[0.22,0.74, 0.56,0.00, -0.85*pi], [0.50,0.20, 0.00,0.54, 0.0], [0.34,0.24, 0.00,0.46, 0.0]]),
        mk(5,  "EYE",      2.1, [[0.18,0.50, 0.64,0.00, pi], [0.18,0.50, 0.64,0.00, -pi], [0.50,0.50, 0.11,0.11, 2*pi]]),
        mk(6,  "TREE",     2.0, [[0.50,0.38, 0.18,0.18, 2*pi], [0.50,0.56, 0.00,0.26, 0.0], [0.28,0.82, 0.44,0.0, 0.0]]),
        mk(7,  "MOUNTAIN", 2.2, [[0.18,0.80, 0.22,-0.56, 0.0], [0.40,0.24, 0.14,0.36, 0.0], [0.54,0.60, 0.16,-0.40, 0.0], [0.70,0.20, 0.14,0.60, 0.0]]),
        mk(8,  "FIRE",     2.5, [[0.24,0.78, 0.52,0.00, -1.15*pi], [0.50,0.78, 0.00,-0.44, 0.45*pi]]),
        mk(9,  "HOUSE",    1.9, [[0.26,0.44, 0.48,0.00, 0.0], [0.26,0.44, 0.00,0.38, 0.0], [0.74,0.44, 0.00,0.38, 0.0], [0.26,0.82, 0.48,0.0, 0.0]]),
        mk(10, "ONE",      4.0, [[0.50,0.20, 0.00,0.62, 0.0], [0.34,0.20, 0.16,0.00, 0.0], [0.34,0.82, 0.32,0.00, 0.0]]),
        mk(11, "MANY",     3.6, [[0.26,0.22, 0.00,0.58, 0.0], [0.50,0.22, 0.00,0.58, 0.0], [0.74,0.22, 0.00,0.58, 0.0], [0.26,0.50, 0.48,0.00, 0.0]]),
        mk(12, "MOON",     2.2, [[0.64,0.20, 0.00,0.60, -0.90*pi], [0.64,0.20, 0.00,0.60, -0.45*pi]]),
        mk(13, "EARTH",    2.5, [[0.20,0.20, 0.60,0.00, 0.0], [0.20,0.50, 0.60,0.00, 0.0], [0.50,0.20, 0.00,0.62, 0.0]]),
        mk(14, "STONE",    2.0, [[0.50,0.20, 0.28,0.30, 0.0], [0.78,0.50,-0.28,0.30, 0.0], [0.50,0.80,-0.28,-0.30, 0.0], [0.22,0.50, 0.28,-0.30, 0.0]]),
        mk(15, "SPEAR",    2.3, [[0.24,0.78, 0.52,-0.56, 0.0], [0.76,0.22,-0.24,0.04, 0.0], [0.76,0.22,-0.04,0.24, 0.0]]),
        mk(16, "BOW",      1.8, [[0.34,0.18, 0.00,0.64, -0.95*pi], [0.34,0.18, 0.00,0.64, 0.0]]),
        mk(17, "BOAT",     1.9, [[0.18,0.62, 0.64,0.00, -0.85*pi], [0.50,0.20, 0.00,0.42, 0.0], [0.50,0.22, 0.24,0.20, 0.0]]),
        mk(18, "BIRD",     2.1, [[0.18,0.34, 0.32,0.22, 0.35*pi], [0.50,0.56, 0.32,-0.22, 0.35*pi], [0.50,0.56, 0.00,0.26, 0.0]]),
        mk(19, "FISH",     2.0, [[0.20,0.50, 0.44,0.00, 0.75*pi], [0.20,0.50, 0.44,0.00, -0.75*pi], [0.64,0.50, 0.18,-0.18, 0.0], [0.64,0.50, 0.18,0.18, 0.0]]),
        mk(20, "HEART",    2.3, [[0.50,0.34,-0.28,-0.14, 0.75*pi], [0.50,0.34, 0.28,-0.14, -0.75*pi], [0.22,0.46, 0.28,0.34, 0.0], [0.78,0.46,-0.28,0.34, 0.0]]),
        mk(21, "STAR",     2.4, [[0.50,0.18, 0.00,0.64, 0.0], [0.22,0.34, 0.56,0.32, 0.0], [0.78,0.34,-0.56,0.32, 0.0]]),
        mk(22, "MOUTH",    2.2, [[0.20,0.50, 0.60,0.00, 0.75*pi], [0.20,0.50, 0.60,0.00, -0.75*pi], [0.24,0.50, 0.52,0.00, 0.0]]),
        mk(23, "SERPENT",  2.1, [[0.26,0.22, 0.46,0.28, -0.80*pi], [0.72,0.50,-0.46,0.30, 0.80*pi]]),
    ]