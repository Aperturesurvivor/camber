"""Goal language, physics unit helpers, and domain presets for Camber."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from numbers import Real

G_ACCEL = 9.80665
P_ATM_PA = 101_325.0
P_VAPOR_WATER_PA = 2_339.0  # ~20 C water vapor pressure
RHO_WATER = 1_000.0
NU_AIR = 1.5e-5
NU_WATER = 1.0e-6
NCRIT_AIR = 9.0
NCRIT_WATER = 4.0

# Outside these ranges the checker has no support, so a goal there is refused.
RE_RANGE = (1.0e4, 1.2e7)
NCRIT_RANGE = (1.0, 14.0)
ALPHA_RANGE = (-10.0, 20.0)
THICKNESS_RANGE = (0.03, 0.30)
TE_THICKNESS_MAX = 0.05

MEDIA: tuple[str, ...] = ("air", "water")
OBJECTIVES: tuple[str, ...] = ("min_cd", "max_ld", "max_cl")


def _check_numbers(obj, what: str, skip: tuple[str, ...] = ()) -> None:
    """Every numeric field must be a finite number. NaN would otherwise pass each limit."""
    for f in fields(obj):
        v = getattr(obj, f.name)
        if f.name in skip or v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
            raise ValueError(f"{what}: {f.name} must be a finite number, got {v!r}.")


def _from_known(cls, data, what: str):
    """Build ``cls`` from a dict, and refuse a name that it does not have."""
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be an object with named fields, got {data!r}.")
    names = [f.name for f in fields(cls)]
    unknown = sorted(set(data) - set(names))
    if unknown:
        raise ValueError(f"{what}: unknown field {', '.join(map(repr, unknown))}. Known fields: {', '.join(names)}.")
    return cls(**data)


def _check_range(v: float, lo_hi: tuple[float, float], what: str) -> None:
    if not lo_hi[0] <= v <= lo_hi[1]:
        raise ValueError(f"{what} is {v:g}. Camber supports {lo_hi[0]:g} to {lo_hi[1]:g}.")


def reynolds_number(speed_mps: float, chord_m: float, nu_m2_s: float) -> float:
    """Compute Reynolds number Re = V * c / nu."""
    if speed_mps <= 0 or chord_m <= 0 or nu_m2_s <= 0:
        raise ValueError(
            f"speed_mps ({speed_mps}), chord_m ({chord_m}), and nu_m2_s ({nu_m2_s}) must be positive."
        )
    return float(speed_mps) * float(chord_m) / float(nu_m2_s)


def cavitation_number(
    speed_mps: float,
    depth_m: float = 0.5,
    *,
    rho_kg_m3: float = RHO_WATER,
    p_atm_pa: float = P_ATM_PA,
    p_v_pa: float = P_VAPOR_WATER_PA,
    g: float = G_ACCEL,
) -> float:
    """Compute cavitation number sigma = (p_atm + rho * g * h - p_v) / (0.5 * rho * V^2)."""
    if speed_mps <= 0:
        raise ValueError(f"speed_mps must be positive for cavitation_number, got {speed_mps}")
    if depth_m < 0:
        raise ValueError(f"depth_m must be non-negative, got {depth_m}")
    q = 0.5 * float(rho_kg_m3) * float(speed_mps) ** 2
    return (float(p_atm_pa) + float(rho_kg_m3) * float(g) * float(depth_m) - float(p_v_pa)) / q


@dataclass(frozen=True)
class OperatingPoint:
    """Single operating condition inside a multi-point Camber goal."""

    name: str
    re: float | None = None
    speed_mps: float | None = None
    alpha: float | None = None
    cl: float | None = None
    cl_tol: float = 0.03
    cl_min: float | None = None
    cl_max: float | None = None
    cd_max: float | None = None
    objective: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise ValueError(f"A point's name must be text, got {self.name!r}.")
        _check_numbers(self, f"Point {self.name!r}", skip=("name", "objective"))
        if self.cl_min is not None and self.cl_max is not None and self.cl_min > self.cl_max:
            raise ValueError(f"Point {self.name!r}: cl_min ({self.cl_min}) is more than cl_max ({self.cl_max}).")
        if self.alpha is not None:
            _check_range(self.alpha, ALPHA_RANGE, f"Point {self.name!r}: alpha")
        if self.re is None and self.speed_mps is None:
            raise ValueError(f"OperatingPoint {self.name!r} requires either re or speed_mps.")
        if self.re is not None and self.re <= 0:
            raise ValueError(f"OperatingPoint {self.name!r} has non-positive re={self.re}.")
        if self.speed_mps is not None and self.speed_mps <= 0:
            raise ValueError(f"OperatingPoint {self.name!r} has non-positive speed_mps={self.speed_mps}.")
        if self.cl_tol <= 0:
            raise ValueError(f"OperatingPoint {self.name!r} has non-positive cl_tol={self.cl_tol}.")
        if self.cd_max is not None and self.cd_max <= 0:
            raise ValueError(f"OperatingPoint {self.name!r} has non-positive cd_max={self.cd_max}.")
        if self.objective is not None and self.objective not in OBJECTIVES:
            raise ValueError(
                f"Unknown objective {self.objective!r} on point {self.name!r}; expected one of {OBJECTIVES}."
            )


@dataclass(frozen=True)
class ThicknessSpec:
    """Section thickness constraint (overall max t/c, or local t/c at at_x)."""

    min: float | None = None
    max: float | None = None
    at_x: float | None = None

    def __post_init__(self) -> None:
        _check_numbers(self, "thickness")
        lo, hi = THICKNESS_RANGE
        if (self.min is not None and self.min > hi) or (self.max is not None and self.max < lo):
            raise ValueError(f"Thickness is a fraction of the chord (0.12 for 12%). Camber supports {lo} to {hi}.")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"ThicknessSpec min ({self.min}) > max ({self.max}).")
        if self.at_x is not None and not (0.02 <= self.at_x <= 0.98):
            raise ValueError(f"ThicknessSpec at_x must lie in [0.02, 0.98], got {self.at_x}.")


@dataclass(frozen=True)
class CavitationSpec:
    """Water cavitation check specification."""

    depth_m: float = 0.5
    margin: float = 0.10
    rho_kg_m3: float = RHO_WATER
    p_atm_pa: float = P_ATM_PA
    p_v_pa: float = P_VAPOR_WATER_PA

    def __post_init__(self) -> None:
        _check_numbers(self, "cavitation")
        if self.depth_m < 0:
            raise ValueError(f"CavitationSpec depth_m must be >= 0, got {self.depth_m}.")
        if not (0.0 <= self.margin < 0.9):
            raise ValueError(f"CavitationSpec margin must lie in [0, 0.9), got {self.margin}.")


@dataclass(frozen=True)
class Goal:
    """Multi-point foil section specification."""

    medium: str = "air"
    points: tuple[OperatingPoint, ...] = ()
    chord_m: float | None = None
    cm_min: float | None = None
    thickness: ThicknessSpec = field(default_factory=ThicknessSpec)
    te_thickness_min: float = 0.0
    cavitation: CavitationSpec | None = None
    ncrit: float | None = None
    nu_m2_s: float | None = None
    n_options: int = 5

    def __post_init__(self) -> None:
        if self.medium not in MEDIA:
            raise ValueError(f"Unknown medium {self.medium!r}; expected one of {MEDIA}.")
        _check_numbers(self, "Goal", skip=("medium", "points", "thickness", "cavitation"))
        if not isinstance(self.thickness, ThicknessSpec) or not isinstance(self.cavitation, (CavitationSpec, type(None))):
            raise ValueError("Goal: thickness and cavitation must be objects with named fields.")
        if self.nu_m2_s is not None and self.nu_m2_s <= 0:
            raise ValueError(f"Goal nu_m2_s must be positive, got {self.nu_m2_s}.")
        if self.te_thickness_min > TE_THICKNESS_MAX:
            raise ValueError(f"te_thickness_min is a fraction of the chord. Camber supports up to {TE_THICKNESS_MAX}, got {self.te_thickness_min}.")
        _check_range(self.effective_ncrit, NCRIT_RANGE, "ncrit")
        if not (1 <= len(self.points) <= 6):
            raise ValueError(f"Goal requires 1 to 6 operating points, got {len(self.points)}.")
        if self.chord_m is not None and self.chord_m <= 0:
            raise ValueError(f"Goal chord_m must be positive, got {self.chord_m}.")
        if self.te_thickness_min < 0:
            raise ValueError(f"Goal te_thickness_min must be >= 0, got {self.te_thickness_min}.")
        if self.n_options < 1:
            raise ValueError(f"Goal n_options must be >= 1, got {self.n_options}.")
        for pt in self.points:
            if pt.re is None and self.chord_m is None:
                raise ValueError(
                    f"Point {pt.name!r} specifies speed_mps without re, so Goal.chord_m is required."
                )
            re = self.point_re(pt)
            _check_range(re, RE_RANGE, f"Point {pt.name!r}: the Reynolds number")
            if pt.re is not None and pt.speed_mps is not None and self.chord_m is not None:
                own = reynolds_number(pt.speed_mps, self.chord_m, self.effective_nu)
                if abs(own - re) > 0.02 * re:
                    raise ValueError(f"Point {pt.name!r}: re ({re:g}) does not agree with speed_mps and chord_m (they give {own:g}). Give one of them.")
            if self.cavitation is not None and self.point_sigma(pt) is None:
                raise ValueError(f"Point {pt.name!r}: the cavitation check needs medium 'water' and speed_mps, or re with chord_m.")

    @property
    def effective_ncrit(self) -> float:
        if self.ncrit is not None:
            return float(self.ncrit)
        return NCRIT_WATER if self.medium == "water" else NCRIT_AIR

    @property
    def effective_nu(self) -> float:
        if self.nu_m2_s is not None:
            return float(self.nu_m2_s)
        return NU_WATER if self.medium == "water" else NU_AIR

    def point_re(self, pt: OperatingPoint) -> float:
        if pt.re is not None:
            return float(pt.re)
        assert pt.speed_mps is not None and self.chord_m is not None
        return reynolds_number(pt.speed_mps, self.chord_m, self.effective_nu)

    def point_sigma(self, pt: OperatingPoint) -> float | None:
        """Return cavitation number sigma for this point, or None if cavitation is off."""
        if self.cavitation is None or self.medium != "water":
            return None
        speed = pt.speed_mps
        if speed is None:
            if self.chord_m is None or pt.re is None:
                return None
            speed = float(pt.re) * self.effective_nu / float(self.chord_m)
        if not math.isfinite(speed) or speed <= 0:
            return None
        return cavitation_number(
            speed,
            depth_m=self.cavitation.depth_m,
            rho_kg_m3=self.cavitation.rho_kg_m3,
            p_atm_pa=self.cavitation.p_atm_pa,
            p_v_pa=self.cavitation.p_v_pa,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["points"] = [asdict(p) for p in self.points]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> Goal:
        if not isinstance(data, dict):
            raise ValueError("A goal must be an object with named fields.")
        d = {k: v for k, v in data.items() if v is not None or k not in ("thickness", "te_thickness_min", "n_options")}
        pts = d.get("points", ())
        if not isinstance(pts, (list, tuple)):
            raise ValueError("Goal: points must be a list.")
        d["points"] = tuple(p if isinstance(p, OperatingPoint) else _from_known(OperatingPoint, {"name": f"point {i + 1}", **p} if isinstance(p, dict) else p, f"Point {i + 1}") for i, p in enumerate(pts))
        for key, kind in (("thickness", ThicknessSpec), ("cavitation", CavitationSpec)):
            if d.get(key) is not None and not isinstance(d[key], kind):
                d[key] = _from_known(kind, d[key], key)
        return _from_known(cls, d, "Goal")

    @classmethod
    def from_json(cls, text: str) -> Goal:
        return cls.from_dict(json.loads(text))


# Built-in example goals
PRESETS: dict[str, Goal] = {
    "small_boat_hydrofoil": Goal(
        medium="water",
        chord_m=0.14,
        points=(
            OperatingPoint(name="takeoff", speed_mps=5.0, cl_min=0.85, cd_max=0.016),
            OperatingPoint(name="cruise", speed_mps=8.5, cl=0.45, cl_tol=0.03, cd_max=0.010, objective="min_cd"),
            OperatingPoint(name="top", speed_mps=12.0, cl=0.22, cl_tol=0.04, cd_max=0.0095),
        ),
        cm_min=-0.12,
        thickness=ThicknessSpec(min=0.10, max=0.14),
        te_thickness_min=0.004,
        cavitation=CavitationSpec(depth_m=0.5, margin=0.10),
        ncrit=4.0,
    ),
    "wing_foil": Goal(
        medium="water",
        chord_m=0.12,
        points=(
            OperatingPoint(name="takeoff", speed_mps=4.0, cl_min=0.90, cd_max=0.016),
            OperatingPoint(name="cruise", speed_mps=7.0, cl=0.45, cl_tol=0.03, cd_max=0.011, objective="min_cd"),
            OperatingPoint(name="top", speed_mps=11.0, cl=0.25, cl_tol=0.05, cd_max=0.010),
        ),
        cm_min=-0.10,
        thickness=ThicknessSpec(min=0.10, max=0.14),
        te_thickness_min=0.004,
        cavitation=CavitationSpec(depth_m=0.5, margin=0.10),
        ncrit=4.0,
    ),
    "efoil": Goal(
        medium="water",
        chord_m=0.13,
        points=(
            OperatingPoint(name="takeoff", speed_mps=4.5, cl_min=0.80, cd_max=0.015),
            OperatingPoint(name="cruise", speed_mps=8.0, cl=0.40, cl_tol=0.03, cd_max=0.010, objective="min_cd"),
            OperatingPoint(name="top", speed_mps=11.5, cl=0.20, cl_tol=0.04, cd_max=0.0095),
        ),
        cm_min=-0.10,
        thickness=ThicknessSpec(min=0.10, max=0.13),
        te_thickness_min=0.004,
        cavitation=CavitationSpec(depth_m=0.5, margin=0.10),
        ncrit=4.0,
    ),
    "rc_glider": Goal(
        medium="air",
        chord_m=0.18,
        points=(
            OperatingPoint(name="thermal", re=1.2e5, cl=0.85, cl_tol=0.04, cd_max=0.016, objective="max_ld"),
            OperatingPoint(name="cruise", re=2.5e5, cl=0.45, cl_tol=0.03, cd_max=0.0095, objective="min_cd"),
            OperatingPoint(name="dash", re=4.5e5, cl=0.18, cl_tol=0.04, cd_max=0.0085),
        ),
        cm_min=-0.10,
        thickness=ThicknessSpec(min=0.075, max=0.105),
        te_thickness_min=0.002,
        ncrit=9.0,
    ),
    "small_uav": Goal(
        medium="air",
        chord_m=0.22,
        points=(
            OperatingPoint(name="climb", re=2.5e5, cl_min=0.95, cd_max=0.018),
            OperatingPoint(name="cruise", re=4.5e5, cl=0.50, cl_tol=0.03, cd_max=0.009, objective="min_cd"),
            OperatingPoint(name="dash", re=7.5e5, cl=0.20, cl_tol=0.04, cd_max=0.008),
        ),
        cm_min=-0.09,
        thickness=ThicknessSpec(min=0.10, max=0.14),
        te_thickness_min=0.003,
        ncrit=9.0,
    ),
    "boat_rudder": Goal(
        medium="water",
        chord_m=0.20,
        points=(
            OperatingPoint(name="neutral", speed_mps=8.0, alpha=0.0, cl=0.0, cl_tol=0.03, cd_max=0.0075, objective="min_cd"),
            OperatingPoint(name="turn", speed_mps=8.0, cl_min=0.65, cd_max=0.014),
        ),
        cm_min=-0.05,
        thickness=ThicknessSpec(min=0.10, max=0.14),
        te_thickness_min=0.004,
        cavitation=CavitationSpec(depth_m=0.5, margin=0.10),
        ncrit=4.0,
    ),
}
