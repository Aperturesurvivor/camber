"""18-parameter Kulfan/CST airfoil geometry, Selig .dat I/O, and geometric validation."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

CST_DIM = 18  # 8 upper + 8 lower + 1 leading_edge_weight + 1 TE_thickness
N_WEIGHTS_PER_SIDE = 8


def cosine_spacing(n_points: int = 100) -> np.ndarray:
    """Cosine-spaced chordwise coordinates in [0, 1] clustered near LE and TE."""
    beta = np.linspace(0.0, math.pi, int(n_points))
    return 0.5 * (1.0 - np.cos(beta))


@lru_cache(maxsize=16)
def _cst_basis(n_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute (x, C(x)*Bernstein(x) [8, N], LEM(x) [N]) for fast CST evaluation."""
    x = cosine_spacing(n_points)
    cls = np.sqrt(np.maximum(x, 0.0)) * (1.0 - x)
    n = N_WEIGHTS_PER_SIDE - 1
    k_idx = np.arange(N_WEIGHTS_PER_SIDE, dtype=int)
    binom = np.array([math.comb(n, int(k)) for k in k_idx], dtype=float)
    # Bernstein basis weighted by class function: shape (8, n_points)
    basis = np.empty((N_WEIGHTS_PER_SIDE, n_points), dtype=float)
    for k in range(N_WEIGHTS_PER_SIDE):
        basis[k] = cls * binom[k] * (x**k) * ((1.0 - x) ** (n - k))
    lem = x * ((1.0 - x) ** (N_WEIGHTS_PER_SIDE + 0.5))
    return x, basis, lem


def cst_to_kulfan_dict(cst: np.ndarray) -> dict:
    """Convert a 1D (18,) or 2D (B, 18) CST array into NeuralFoil's kulfan_parameters dict."""
    arr = np.asarray(cst, dtype=float)
    if arr.ndim == 1:
        if arr.shape[0] != CST_DIM:
            raise ValueError(f"Expected 18 CST parameters, got shape {arr.shape}")
        return {
            "upper_weights": arr[:8],
            "lower_weights": arr[8:16],
            "leading_edge_weight": float(arr[16]),
            "TE_thickness": float(arr[17]),
        }
    if arr.ndim == 2 and arr.shape[1] == CST_DIM:
        return {
            "upper_weights": arr[:, :8].T,
            "lower_weights": arr[:, 8:16].T,
            "leading_edge_weight": arr[:, 16],
            "TE_thickness": arr[:, 17],
        }
    raise ValueError(f"Expected shape (18,) or (B, 18), got {arr.shape}")


def cst_surfaces(cst: np.ndarray, n_points_per_side: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (x, y_upper, y_lower) for a single (18,) or batch (B, 18) CST array."""
    arr = np.asarray(cst, dtype=float)
    x, basis, lem = _cst_basis(n_points_per_side)
    if arr.ndim == 1:
        if arr.shape[0] != CST_DIM:
            raise ValueError(f"Expected 18 CST parameters, got shape {arr.shape}")
        yu = arr[:8] @ basis + 0.5 * arr[17] * x + arr[16] * lem
        yl = arr[8:16] @ basis - 0.5 * arr[17] * x + arr[16] * lem
        return x, yu, yl
    if arr.ndim == 2 and arr.shape[1] == CST_DIM:
        yu = arr[:, :8] @ basis + 0.5 * arr[:, 17:18] * x[None, :] + arr[:, 16:17] * lem[None, :]
        yl = arr[:, 8:16] @ basis - 0.5 * arr[:, 17:18] * x[None, :] + arr[:, 16:17] * lem[None, :]
        return x, yu, yl
    raise ValueError(f"Expected shape (18,) or (B, 18), got {arr.shape}")


def cst_to_coordinates(cst: np.ndarray, n_points_per_side: int = 100) -> np.ndarray:
    """Return Selig-ordered (2*n_points_per_side - 1, 2) coordinates: TE -> upper -> LE -> lower -> TE."""
    x, yu, yl = cst_surfaces(np.asarray(cst, dtype=float), n_points_per_side=n_points_per_side)
    xs = np.concatenate((x[::-1], x[1:]))
    ys = np.concatenate((yu[::-1], yl[1:]))
    return np.stack((xs, ys), axis=1)


def thickness_at_x(cst: np.ndarray, x_query: float) -> float:
    """Evaluate local airfoil thickness t(x)/c at chord station x_query in (0, 1)."""
    xq = float(x_query)
    if not (0.0 <= xq <= 1.0):
        raise ValueError(f"x_query must lie in [0, 1], got {xq}")
    arr = np.asarray(cst, dtype=float)
    cls = math.sqrt(max(xq, 0.0)) * (1.0 - xq)
    n = N_WEIGHTS_PER_SIDE - 1
    b = np.array(
        [cls * math.comb(n, k) * (xq**k) * ((1.0 - xq) ** (n - k)) for k in range(N_WEIGHTS_PER_SIDE)],
        dtype=float,
    )
    # LEM cancels out in (y_upper - y_lower)
    return float((arr[:8] - arr[8:16]) @ b + arr[17] * xq)


def le_radius(cst: np.ndarray) -> float:
    """Compute effective leading-edge radius from CST leading-edge weights (N1=0.5)."""
    arr = np.asarray(cst, dtype=float)
    u0 = float(arr[0])
    l0 = float(arr[8])
    if u0 <= 0.0 or l0 >= 0.0:
        return 0.0
    # Upper r_le = 0.5 * u0^2, lower r_le = 0.5 * l0^2; mean matches KulfanAirfoil.LE_radius()
    return 0.25 * (u0 * u0 + l0 * l0)


def validate_cst_geometry(
    cst: np.ndarray,
    *,
    min_thickness: float = 0.03,
    max_thickness: float = 0.30,
    min_le_radius: float = 0.0008,
    max_te_thickness: float = 0.05,
    n_points_per_side: int = 100,
) -> tuple[bool, dict, list[str]]:
    """Validate thin/thick CST airfoil geometry; reject self-crossing or degenerate sections."""
    arr = np.asarray(cst, dtype=float)
    errors: list[str] = []
    if arr.shape != (CST_DIM,):
        return False, {}, [f"Expected shape ({CST_DIM},), got {arr.shape}."]
    if not np.all(np.isfinite(arr)):
        return False, {}, ["CST parameters contain NaN or Inf."]

    te = float(arr[17])
    if te < -1e-6:
        errors.append(f"Negative trailing-edge thickness {te:.5f}.")
    if te > max_te_thickness:
        errors.append(f"Trailing-edge thickness {te:.5f} exceeds {max_te_thickness:.4f}.")

    x, yu, yl = cst_surfaces(arr, n_points_per_side=n_points_per_side)
    thickness = yu - yl
    camber = 0.5 * (yu + yl)

    # Interior points (exclude exact LE x=0 where thickness=0 and TE x=1 where thickness=te)
    interior = thickness[1:-1]
    min_interior_t = float(np.min(interior))
    if min_interior_t <= 1e-5:
        errors.append(f"Upper and lower surfaces cross or pinch (min interior thickness {min_interior_t:.6f}).")

    idx_max_t = int(np.argmax(thickness))
    max_t = float(thickness[idx_max_t])
    x_max_t = float(x[idx_max_t])
    max_camb = float(camber[int(np.argmax(np.abs(camber)))])

    if max_t < min_thickness:
        errors.append(f"Max thickness {max_t:.4f} below floor {min_thickness:.4f}.")
    if max_t > max_thickness:
        errors.append(f"Max thickness {max_t:.4f} above ceiling {max_thickness:.4f}.")

    r_le = le_radius(arr)
    if arr[0] <= 0.0 or arr[8] >= 0.0 or r_le < min_le_radius:
        errors.append(f"Leading-edge radius {r_le:.5f} below floor {min_le_radius:.5f}.")

    metrics = {
        "max_thickness": max_t,
        "x_max_thickness": x_max_t,
        "min_interior_thickness": min_interior_t,
        "max_camber": max_camb,
        "te_thickness": te,
        "le_radius": r_le,
    }
    return len(errors) == 0, metrics, errors


def validate_cst_batch(
    cst_batch: np.ndarray,
    *,
    min_thickness: float = 0.03,
    max_thickness: float = 0.30,
    min_le_radius: float = 0.0008,
    max_te_thickness: float = 0.05,
    n_points_per_side: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized geometry filter returning (valid_mask [B], max_thickness [B])."""
    arr = np.asarray(cst_batch, dtype=float)
    finite = np.all(np.isfinite(arr), axis=1)
    _x, yu, yl = cst_surfaces(np.where(np.isfinite(arr), arr, 0.0), n_points_per_side=n_points_per_side)
    t = yu - yl
    min_int = np.min(t[:, 1:-1], axis=1)
    max_t = np.max(t, axis=1)
    te = arr[:, 17]
    u0 = arr[:, 0]
    l0 = arr[:, 8]
    r_le = 0.25 * (u0 * u0 + l0 * l0)
    valid = (
        finite
        & (te >= -1e-6)
        & (te <= max_te_thickness)
        & (min_int > 1e-5)
        & (max_t >= min_thickness)
        & (max_t <= max_thickness)
        & (u0 > 0.0)
        & (l0 < 0.0)
        & (r_le >= min_le_radius)
    )
    return valid, max_t


def write_selig_dat(
    cst: np.ndarray,
    name: str = "camber-foil",
    *,
    n_points_per_side: int = 100,
) -> str:
    """Serialize CST parameters to a standard Selig .dat file (readable by XFoil & XFLR5)."""
    coords = cst_to_coordinates(cst, n_points_per_side=n_points_per_side)
    clean_name = name.replace("\n", " ").strip() or "camber-foil"
    lines = [clean_name]
    for xi, yi in coords:
        lines.append(f"  {xi:10.6f}  {yi:10.6f}")
    return "\n".join(lines) + "\n"


def parse_selig_dat(text: str) -> tuple[str, np.ndarray]:
    """Parse a Selig-format .dat file into (name, coordinates [N, 2])."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 5:
        raise ValueError("Selig .dat file is too short.")
    name = lines[0]
    pts: list[tuple[float, float]] = []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) >= 2:
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if len(pts) < 10:
        raise ValueError(f"Parsed only {len(pts)} coordinate pairs from .dat file.")
    return name, np.asarray(pts, dtype=float)
