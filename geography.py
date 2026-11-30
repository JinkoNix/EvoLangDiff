"""
geography.py — Spatial PDE Operators, Northern-Italy-Inspired Relief,
Dendritic Hydrology, and Stateful Planetary Ecology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
import numpy as np

_CARDINAL_SLICES = [
    (slice(None, -2), slice(1, -1)),
    (slice(2, None), slice(1, -1)),
    (slice(1, -1), slice(None, -2)),
    (slice(1, -1), slice(2, None)),
]

_DIAGONAL_SLICES = [
    (slice(None, -2), slice(None, -2)),
    (slice(None, -2), slice(2, None)),
    (slice(2, None), slice(None, -2)),
    (slice(2, None), slice(2, None)),
]


def diffuse_masked_2d(f: np.ndarray, D: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.float32)
    if f.ndim == 3:
        m = m[..., np.newaxis]
        D = D[..., np.newaxis]
        fp = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode='edge')
        Dp = np.pad(D, ((1, 1), (1, 1), (0, 0)), mode='edge')
        mp = np.pad(m, ((1, 1), (1, 1), (0, 0)), mode='edge')
    else:
        fp = np.pad(f, 1, mode='edge')
        Dp = np.pad(D, 1, mode='edge')
        mp = np.pad(m, 1, mode='edge')

    cardinal_flux = sum(0.5 * (Dp[s] + D) * mp[s] * (fp[s] - f) for s in _CARDINAL_SLICES)
    diagonal_flux = sum(0.5 * (Dp[s] + D) * mp[s] * (fp[s] - f) for s in _DIAGONAL_SLICES)
    return ((2.0 / 3.0) * cardinal_flux + (1.0 / 6.0) * diagonal_flux) * m


def laplacian_isotropic_2d(f: np.ndarray) -> np.ndarray:
    fp = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode='edge') if f.ndim == 3 else np.pad(f, 1, mode='edge')
    cardinal = sum(fp[s] for s in _CARDINAL_SLICES)
    diagonal = sum(fp[s] for s in _DIAGONAL_SLICES)
    return (2.0 / 3.0) * cardinal + (1.0 / 6.0) * diagonal - (10.0 / 3.0) * f


def conservative_advection_divergence_2d(
    p: np.ndarray, vx: np.ndarray, vy: np.ndarray, mobility: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    m = mask.astype(np.float32)
    face_mx = 0.5 * (mobility[:, :-1] + mobility[:, 1:]) * m[:, :-1] * m[:, 1:]
    face_vx = 0.5 * (vx[:, :-1] + vx[:, 1:])
    fx = face_mx * np.where(face_vx >= 0.0, p[:, :-1], p[:, 1:]) * face_vx

    face_my = 0.5 * (mobility[:-1, :] + mobility[1:, :]) * m[:-1, :] * m[1:, :]
    face_vy = 0.5 * (vy[:-1, :] + vy[1:, :])
    fy = face_my * np.where(face_vy >= 0.0, p[:-1, :], p[1:, :]) * face_vy

    div = np.zeros_like(p, dtype=np.float32)
    div[:, :-1] -= fx
    div[:, 1:] += fx
    div[:-1, :] -= fy
    div[1:, :] += fy
    return div


def conservative_flux_divergence_2d(
    p: np.ndarray, potential: np.ndarray, mobility: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    if mask is None:
        mask = np.ones_like(p, dtype=bool)
    m = mask.astype(np.float32)

    face_mx = 0.5 * (mobility[:, :-1] + mobility[:, 1:]) * m[:, :-1] * m[:, 1:]
    grad_fx = potential[:, 1:] - potential[:, :-1]
    fx = face_mx * np.where(grad_fx >= 0.0, p[:, :-1], p[:, 1:]) * grad_fx

    face_my = 0.5 * (mobility[:-1, :] + mobility[1:, :]) * m[:-1, :] * m[1:, :]
    grad_fy = potential[1:, :] - potential[:-1, :]
    fy = face_my * np.where(grad_fy >= 0.0, p[:-1, :], p[1:, :]) * grad_fy

    div = np.zeros_like(p, dtype=np.float32)
    div[:, :-1] -= fx
    div[:, 1:] += fx
    div[:-1, :] -= fy
    div[1:, :] += fy
    return div


def upwind_shadow(b: np.ndarray, wind: np.ndarray, K: int = 8, lam: float = 0.75) -> np.ndarray:
    H, W = b.shape
    P = K + 1
    bp = np.pad(b, P, mode='edge')
    out = np.zeros_like(b, dtype=np.float32)
    for k in range(1, K + 1):
        dr = int(round(-wind[1] * k))
        dc = int(round(-wind[0] * k))
        out += (lam ** k) * bp[P + dr : P + dr + H, P + dc : P + dc + W]
    return out * (1.0 - lam)


def chaikin_smooth(points: list[list[float]], iterations: int = 2) -> list[list[float]]:
    if len(points) < 3:
        return points
    pts = points
    for _ in range(iterations):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            new_pts.append([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1], p0[2]])
            new_pts.append([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1], p1[2]])
        new_pts.append(pts[-1])
        pts = new_pts
    return pts


@dataclass
class Lake:
    x: float
    y: float
    radius: float
    discharge: float
    angle: float = 0.0

    def to_dict(self) -> dict:
        return {
            "x": round(float(self.x), 2), "y": round(float(self.y), 2),
            "radius": round(float(self.radius), 2), "discharge": round(float(self.discharge), 2),
            "angle": round(float(self.angle), 2),
        }


class GeographyEngine:
    @staticmethod
    def noise_2d(grid, freq: float) -> np.ndarray:
        g_size = max(4, int(math.ceil(freq)) + 2)
        g_arr = grid.rng.random((g_size, g_size), dtype=np.float32)
        u, v = grid.X_grid * freq, grid.Y_grid * freq
        iu = np.floor(u).astype(np.int32) % (g_size - 1)
        iv = np.floor(v).astype(np.int32) % (g_size - 1)
        fu, fv = u - np.floor(u), v - np.floor(v)
        su, sv = fu * fu * (3.0 - 2.0 * fu), fv * fv * (3.0 - 2.0 * fv)
        n00, n01 = g_arr[iv, iu], g_arr[iv, iu + 1]
        n10, n11 = g_arr[iv + 1, iu], g_arr[iv + 1, iu + 1]
        return ((n00 * (1.0 - su) + n01 * su) * (1.0 - sv) + (n10 * (1.0 - su) + n11 * su) * sv) * 2.0 - 1.0

    @classmethod
    def init_geography(cls, grid) -> None:
        x, y = grid.X_grid, grid.Y_grid
        fbm = 0.52 * cls.noise_2d(grid, 2.6) + 0.26 * cls.noise_2d(grid, 5.8) + 0.14 * cls.noise_2d(grid, 12.0) + 0.08 * cls.noise_2d(grid, 24.0)
        hills = 0.34 * np.sign(fbm) * (np.abs(fbm) ** 1.15)

        wx = x + 0.09 * cls.noise_2d(grid, 3.0)
        wy = y + 0.09 * cls.noise_2d(grid, 3.0)

        alpine_arc = 0.24 + 0.07 * np.cos((wx - 0.50) * 5.2) + 0.03 * np.sin(wx * 14.0)
        alpine_mask = np.exp(-(((wy - alpine_arc) / 0.11) ** 2)) * np.exp(-(((wx - 0.50) / 0.42) ** 2))
        alpine_ridges = ((1.0 - np.abs(cls.noise_2d(grid, 6.5))) ** 2.1) * alpine_mask * 1.15

        piedmont_y = alpine_arc + 0.105
        piedmont_basins = -0.11 * np.exp(-(((wy - piedmont_y) / 0.045) ** 2)) * (0.5 + 0.5 * np.sin(wx * 28.0)) * np.exp(-(((wx - 0.50) / 0.38) ** 2))

        plain_mask = np.exp(-(((wy - 0.47) / 0.13) ** 2)) * np.exp(-(((wx - 0.50) / 0.36) ** 2))
        plain_shelf = 0.12 * plain_mask + 0.04 * (0.85 - wx) * plain_mask

        apennine_x = 0.46 + 0.14 * np.sin(wy * 5.0)
        apennine_mask = np.exp(-(((wx - apennine_x) / 0.12) ** 2)) * np.exp(-(((wy - 0.70) / 0.18) ** 2))
        apennine_ridges = ((1.0 - np.abs(cls.noise_2d(grid, 5.2))) ** 1.9) * apennine_mask * 0.72

        dx, dy = x - 0.50, y - 0.50
        radial_mask = np.clip(1.0 - (dx ** 2 + dy ** 2) * 2.25, -0.4, 1.0)
        raw_continental = (hills * (1.0 - 0.75 * plain_mask) + alpine_ridges + piedmont_basins + plain_shelf + apennine_ridges) * radial_mask - 0.03

        arch_env = np.exp(-(((x - 0.17) * 3.2) ** 2 + ((y - 0.72) * 2.8) ** 2) / 0.032)
        west_arch = -0.32 + 0.76 * arch_env * (0.58 + 0.42 * cls.noise_2d(grid, 7.5))
        east_isle = -0.26 + 0.80 * np.exp(-(((x - 0.82) * 3.0) ** 2 + ((y - 0.35) * 3.0) ** 2) / 0.028) * (0.65 + 0.35 * cls.noise_2d(grid, 6.0))
        south_isles = -0.28 + 0.70 * np.exp(-(((x - 0.74) * 3.1) ** 2 + ((y - 0.78) * 3.1) ** 2) / 0.025) * (0.58 + 0.42 * cls.noise_2d(grid, 8.0))

        grid.elev = np.clip(np.maximum.reduce([raw_continental, west_arch, east_isle, south_isles]), -1.0, 1.25).astype(np.float32)
        grad_ey, grad_ex = np.gradient(grid.elev)
        grid.slope = np.sqrt(grad_ey ** 2 + grad_ex ** 2).astype(np.float32)
        grid.roughness = np.clip(grid.slope / 0.15, 0.0, 1.0).astype(np.float32)
        grid._elev_version += 1

    @classmethod
    def init_hydrology(cls, grid) -> None:
        grad_y, grad_x = np.gradient(grid.elev)
        slope_lift = grad_x * grid.wind[0] + grad_y * grid.wind[1]
        orographic_rain = np.where(slope_lift > 0, np.minimum(0.45, slope_lift * 4.5), 0.0)
        moisture = 0.28 + orographic_rain + 0.16 * np.maximum(0.0, np.sin(grid.X_grid * 3.2 + grid.Y_grid * 2.6))

        grid.discharge.fill(0.0)
        river_paths: list[list[list[float]]] = []
        lakes: list[Lake] = []
        river_owner = np.full((grid.H, grid.W), -1, dtype=np.int32)

        spring_mask = (grid.elev > 0.18) & ((orographic_rain > 0.02) | (grid.elev > 0.34))
        sy_arr, sx_arr = np.nonzero(spring_mask)
        if len(sy_arr) > 0:
            order = np.argsort(-(grid.elev[sy_arr, sx_arr] * 1.4 + moisture[sy_arr, sx_arr]))
            sy_arr, sx_arr = sy_arr[order], sx_arr[order]

        chosen_springs: list[tuple[float, float]] = []
        for sy, sx in zip(sy_arr, sx_arr):
            if not any(math.hypot(sx - cx, sy - cy) < 2.8 for cx, cy in chosen_springs):
                chosen_springs.append((float(sx), float(sy)))
                if len(chosen_springs) >= 36:
                    break

        for r_idx, (start_x, start_y) in enumerate(chosen_springs):
            pos = np.array([start_x, start_y], dtype=np.float32)
            vel = np.zeros(2, dtype=np.float32)
            acc_discharge = 0.30
            raw_path: list[list[float]] = [[float(pos[0]), float(pos[1]), float(acc_discharge)]]
            visited = set()
            prev_slope = 0.0

            for _ in range(140):
                ix, iy = int(np.clip(round(pos[0]), 0, grid.W - 1)), int(np.clip(round(pos[1]), 0, grid.H - 1))
                existing_owner = int(river_owner[iy, ix])
                if existing_owner >= 0 and existing_owner != r_idx:
                    raw_path.append([float(ix), float(iy), float(acc_discharge)])
                    grid.discharge[iy, ix] += acc_discharge * 0.80
                    break

                river_owner[iy, ix] = r_idx
                acc_discharge += 0.08 + 0.14 * float(moisture[iy, ix])
                grid.discharge[iy, ix] += acc_discharge
                visited.add((ix, iy))

                if grid.elev[iy, ix] <= 0.0:
                    break

                gx, gy = grad_x[iy, ix], grad_y[iy, ix]
                slope_vec = np.array([-gx, -gy], dtype=np.float32)
                norm_s = float(np.linalg.norm(slope_vec))

                if norm_s < 0.015 or (prev_slope > 0.045 and norm_s < 0.024 and grid.elev[iy, ix] > 0.04):
                    if grid.elev[iy, ix] > 0.03 and not any(math.hypot(pos[0] - lk.x, pos[1] - lk.y) < 2.6 for lk in lakes):
                        lk_ang = math.atan2(float(vel[1]), float(vel[0])) if float(np.linalg.norm(vel)) > 1e-4 else 0.0
                        lakes.append(Lake(x=float(pos[0]), y=float(pos[1]), radius=0.60 + 0.25 * math.sqrt(acc_discharge), discharge=acc_discharge, angle=lk_ang))

                if norm_s < 0.012:
                    best_target, min_e = None, 999.0
                    for radius in range(2, 6):
                        for dy_s in range(-radius, radius + 1):
                            for dx_s in range(-radius, radius + 1):
                                nx, ny = int(np.clip(ix + dx_s, 0, grid.W - 1)), int(np.clip(iy + dy_s, 0, grid.H - 1))
                                if (nx, ny) not in visited and grid.elev[ny, nx] < min_e:
                                    min_e = grid.elev[ny, nx]
                                    best_target = np.array([dx_s, dy_s], dtype=np.float32)
                        if best_target is not None and min_e < grid.elev[iy, ix]:
                            break
                    if best_target is not None:
                        slope_vec = best_target / (np.linalg.norm(best_target) + 1e-4)
                    else:
                        break

                prev_slope = norm_s
                vel = 0.35 * vel + 0.65 * (slope_vec / (np.linalg.norm(slope_vec) + 1e-4))
                pos += vel * 0.72
                if pos[0] < 0.5 or pos[0] >= grid.W - 0.5 or pos[1] < 0.5 or pos[1] >= grid.H - 0.5:
                    break
                raw_path.append([float(pos[0]), float(pos[1]), float(acc_discharge)])

            if len(raw_path) >= 4:
                river_paths.append(chaikin_smooth(raw_path, iterations=2))

        grid.river_paths, grid.lakes = river_paths, lakes
        grid._elev_version += 1
        cls.update_climate(grid, epoch=0)

    @staticmethod
    def ensure_terrain_cache(grid) -> dict[str, Any]:
        if grid._terrain_cache.get("ver") != grid._elev_version:
            grad_y, grad_x = np.gradient(grid.elev)
            slope_lift = grad_x * grid.wind[0] + grad_y * grid.wind[1]
            oro = np.where(slope_lift > 0, np.minimum(0.45, slope_lift * 5.0), 0.0).astype(np.float32)
            high_barrier = np.maximum(0.0, grid.elev - 0.20)
            rainshadow = (upwind_shadow(high_barrier, grid.wind, K=8, lam=0.75) * 0.70).astype(np.float32)
            fluvial = (2.6 * np.log1p(grid.discharge)).astype(np.float32)
            coastal = np.where((grid.elev > 0.0) & (grid.elev < 0.12), 2.8, 0.0).astype(np.float32)
            land_m = (grid.elev > 0.0).astype(np.float32)
            c_edge = np.clip(np.sqrt(np.gradient(land_m, axis=0) ** 2 + np.gradient(land_m, axis=1) ** 2) * 3.0, 0.0, 1.0).astype(np.float32)
            grid._terrain_cache = {
                "ver": grid._elev_version, "oro": oro, "rainshadow": rainshadow,
                "fluvial": fluvial, "coastal": coastal, "coast_edge": c_edge,
                "slope_exp": np.exp(-6.0 * grid.slope).astype(np.float32),
                "mobility": (0.065 * np.exp(-5.0 * grid.slope) * land_m).astype(np.float32),
                "river_conduit": np.clip(grid.discharge / 3.0, 0.0, 2.5).astype(np.float32),
                "river_junction": (0.85 * np.log1p(grid.discharge)).astype(np.float32),
                "ambient_moisture": (0.35 + 0.22 * np.sin(grid.X_grid * 3.2 + grid.Y_grid * 2.6)).astype(np.float32),
            }
        return grid._terrain_cache

    @classmethod
    def update_climate(cls, grid, epoch: int) -> None:
        tc = cls.ensure_terrain_cache(grid)
        land_mask = grid.elev > 0.0
        season = math.sin(2.0 * math.pi * (epoch % 12) / 12.0)

        insolation = np.clip(np.sin(np.pi * np.clip(grid.Y_grid + season * 0.08, 0.0, 1.0)), 0.0, 1.0)
        base_thermal = 0.06 + 0.88 * (insolation ** 1.35)
        sea_thermal = np.clip(0.05 + 0.72 * (insolation ** 1.2), 0.02, 0.82)
        land_temp = np.clip(base_thermal - 1.25 * np.maximum(0.0, grid.elev), 0.02, 1.0)
        grid.temp = np.where(grid.elev <= 0.0, sea_thermal, land_temp)

        raw_hum = np.where(grid.elev <= 0.0, 0.88, tc["ambient_moisture"] + tc["oro"] - tc["rainshadow"])
        grid.hum = np.clip(raw_hum, 0.05, 0.98)

        thermal_gate = np.tanh(4.5 * np.maximum(0.0, grid.temp - 0.18))
        pet = 0.20 + 0.90 * grid.temp
        water_avail = (grid.hum + np.clip(grid.discharge / 2.5, 0.0, 2.5) * 0.35) / np.maximum(0.10, pet)
        climax_veg = 0.95 * thermal_gate * (water_avail / (0.85 + water_avail))
        thermal_fauna_peak = np.exp(-((grid.temp - 0.55) ** 2) / 0.12)

        if epoch == 0:
            grid.veg = np.where(land_mask, np.clip(climax_veg, 0.01, 0.98), 0.0)
            grid.fauna = np.where(land_mask, np.clip(2.5 * (grid.veg ** 0.8) * thermal_fauna_peak * (1.0 + 0.4 * np.tanh(grid.discharge)), 0.02, 3.5), 0.0)
            grid.cropland.fill(0.0)
            grid.herds.fill(0.0)
        else:
            agri_tech = 1.0 / (1.0 + np.exp(-3.5 * (grid.infrastructure - 0.85)))
            target_crop = climax_veg * grid.soil_health * agri_tech * np.tanh(grid.pop * 0.55) * (0.65 + 0.35 * grid.attention[..., 0] / 1.5)
            grid.cropland = np.where(land_mask, np.clip(grid.cropland + 0.08 * (target_crop - grid.cropland), 0.0, 1.2), 0.0)

            alluvial_silt = 0.015 * np.tanh(grid.discharge * 0.85) + 0.008 * np.tanh(grid.infrastructure * 0.30)
            farming_drain = 0.020 * grid.cropland + 0.009 * np.clip(grid.pop / 3.5, 0.0, 1.5) * (grid.attention[..., 0] / 1.5)
            grid.soil_health = np.clip(grid.soil_health + (0.008 + alluvial_silt - farming_drain), 0.24, 1.0)

            k_veg = np.maximum(0.02, climax_veg * grid.soil_health * (1.0 - 0.68 * np.clip(grid.cropland, 0.0, 1.0)) * np.exp(-0.14 * grid.pop))
            clearing = 0.045 * grid.cropland + 0.028 * np.tanh(grid.pop * 0.45) * (grid.attention[..., 0] / 1.5)
            d_veg = 0.050 * grid.veg * (1.0 - grid.veg / k_veg) - clearing * grid.veg
            grid.veg = np.where(land_mask, np.clip(grid.veg + d_veg, 0.005, 0.98), 0.0)

            k_fauna = np.maximum(0.02, 2.5 * (grid.veg ** 0.8) * thermal_fauna_peak * (1.0 + 0.4 * np.tanh(grid.discharge)))
            hunt_rate = 0.085 * np.tanh(grid.pop * 0.65) * (0.6 + 0.4 * grid.attention[..., 1])
            d_fauna = 0.08 * grid.fauna * (1.0 - grid.fauna / k_fauna) - hunt_rate * grid.fauna
            grid.fauna = np.where(land_mask, np.clip(grid.fauna + d_fauna, 0.01, 3.5), 0.0)

            target_herds = 1.8 * (0.4 + 0.6 * grid.veg) * thermal_fauna_peak * np.tanh(grid.pop * 0.8) * (grid.attention[..., 1] / 1.5) * np.exp(-0.12 * grid.infrastructure)
            grid.herds = np.where(land_mask, np.clip(grid.herds + 0.07 * (target_herds - grid.herds), 0.0, 2.5), 0.0)

        base_food = grid.veg * 1.4 + grid.cropland * 3.8 + (grid.fauna + grid.herds) * 1.5 + tc["fluvial"] + tc["coastal"]
        grid.base_capacity = np.where(land_mask, np.clip(0.12 + 0.65 * (base_food ** 1.28), 0.05, 25.0), 0.0)
        grid.capacity = np.clip(grid.base_capacity * (1.0 + 0.55 * np.log1p(grid.infrastructure * 0.40)), 0.05, 45.0)
        grid.resource_value = np.where(land_mask, base_food * (1.0 + grid.elev * 0.2) * (1.0 + 0.3 * np.log1p(grid.infrastructure)), 0.0)

    @staticmethod
    def evaluate_site_semantic_vector(grid, x: float, y: float) -> list[float]:
        ix, iy = int(np.clip(round(x), 0, grid.W - 1)), int(np.clip(round(y), 0, grid.H - 1))
        disch, elev, veg, pop, infra = grid.discharge[iy, ix], grid.elev[iy, ix], grid.veg[iy, ix], grid.pop[iy, ix], grid.infrastructure[iy, ix]
        return [
            float(np.clip(0.20 + 0.60 * max(0.0, elev) + 0.40 * (1.0 - veg), 0.0, 1.0)),
            float(np.clip(0.15 + 0.70 * veg + 0.30 * math.tanh(pop * 0.4), 0.0, 1.0)),
            float(np.clip(0.30 + 0.50 * veg - 0.25 * max(0.0, elev), 0.0, 1.0)),
            float(np.clip(0.20 + 0.60 * math.tanh(infra * 0.25) + 0.35 * max(0.0, elev), 0.0, 1.0)),
            float(np.clip(0.15 + 0.65 * math.tanh(disch * 0.35) + 0.30 * math.tanh(pop * 0.25), 0.0, 1.0)),
            float(np.clip(0.10 + 0.80 * math.tanh(pop * 0.35) + 0.20 * math.tanh(infra * 0.2), 0.0, 1.0)),
            float(np.clip(0.20 + 0.60 * (1.0 - grid.permeability[iy, ix]), 0.0, 1.0)),
        ]