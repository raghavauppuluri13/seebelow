"""Simulated tissue phantom, probe and depth camera. STAND-IN, not the authors' code or data.

Everything that the paper or the released constants give is taken from there (layer thickness,
tumour models, probe tip, force and depth limits, oscillation, time limits, ROI and crop
polygons). The tissue stiffnesses, the noise and the sliding law are our own choices.
All lengths in metres, forces in newtons.
"""
import numpy as np
from scipy.ndimage import grey_dilation, map_coordinates

import seebelow.utils.constants as sc
from seebelow.utils.control_utils import generate_joint_space_min_jerk

# From the paper (section III)
LAYERS = 0.004 + 0.015  # skin and fat above the muscle
TIP_RADIUS = 0.0025  # probe tip of 5 mm diameter
# Our choices, fixed before the first run
MUSCLE_Z = 0.060  # height of the muscle in the robot frame
CURVE_RADIUS = 0.100  # curvature of the layers along x
K_SOFT = 100.0  # N/m, skin and fat
K_MUSCLE = 1000.0  # N/m
K_TUMOR = 20000.0  # N/m, rigid print and arm compliance
FORCE_NOISE = 0.05  # N
POS_NOISE = 0.0001  # m, recorded tip position
AIM_NOISE = 0.0005  # m, lateral error of each palpation
CAMERA_NOISE = 0.0003  # m, depth scans
OSC_GAIN = 1.0  # 1/s, commanded offset to lateral speed
SLIDE = 0.003  # m/s of downhill sliding for slope 1
MAX_SLOPE = 2.0
CELL = 0.00025  # resolution of the height maps
CONTACT_STEP = 0.00002


def polygon_center(poly):
    """Middle of the bounding box of a crop polygon (x, y)."""
    return (poly[:, :2].min(axis=0) + poly[:, :2].max(axis=0)) / 2


def read_stl(path):
    """Triangles (n, 3, 3) of a binary STL file in millimetres, returned in metres."""
    raw = path.read_bytes()
    count = int(np.frombuffer(raw[80:84], "<u4")[0])
    kind = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(raw[84:84 + 50 * count], dtype=kind)["v"].astype(float) * 0.001


def rasterise(triangles, axis):
    """Upper height of the triangles over each cell (0 where there is none)."""
    relief = np.zeros((len(axis), len(axis)))
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    for tri in triangles:
        a, b, c = tri
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-16:
            continue
        lo = np.searchsorted(axis, tri[:, :2].min(axis=0) - 1e-9)
        hi = np.searchsorted(axis, tri[:, :2].max(axis=0) + 1e-9)
        px = gx[lo[0]:hi[0], lo[1]:hi[1]] - a[0]
        py = gy[lo[0]:hi[0], lo[1]:hi[1]] - a[1]
        u = (px * (c[1] - a[1]) - py * (c[0] - a[0])) / det
        v = (py * (b[0] - a[0]) - px * (b[1] - a[1])) / det
        z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
        ok = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        part = relief[lo[0]:hi[0], lo[1]:hi[1]]
        part[ok] = np.maximum(part[ok], z[ok])
    return relief


def footprint(triangles, half=0.02):
    """Positions (n, 2) of a grid around the tumour and whether each is covered by it."""
    axis = np.arange(-half, half + CELL / 2, CELL)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()]), (rasterise(triangles, axis) > 0).ravel()


class Phantom:
    """Muscle with one tumour on it, below skin and fat; heights as functions of (x, y)."""

    def __init__(self, triangles, center):
        """triangles: tumour with its base at z = 0; center: its position (x, y)."""
        self.center = np.asarray(center, dtype=float)
        self.half = 0.06
        axis = np.arange(-self.half, self.half + CELL / 2, CELL)
        self.gx, self.gy = np.meshgrid(axis, axis, indexing="ij")
        relief = rasterise(triangles, axis)
        self.muscle = MUSCLE_Z - self.gx**2 / (2 * CURVE_RADIUS)
        self.tumor_mask = relief > 0
        self.inner = np.where(self.tumor_mask, np.maximum(relief + MUSCLE_Z, self.muscle),
                              self.muscle)
        # Height of the lowest point of a spherical tip when it touches the surface.
        n = int(round(TIP_RADIUS / CELL))
        off = np.arange(-n, n + 1) * CELL
        ox, oy = np.meshgrid(off, off, indexing="ij")
        inside = ox**2 + oy**2 <= TIP_RADIUS**2 + 1e-12
        ball = np.where(inside,
                        np.sqrt(np.maximum(TIP_RADIUS**2 - ox**2 - oy**2, 0)) - TIP_RADIUS, 0)
        self.touch = grey_dilation(self.inner, footprint=inside, structure=ball)
        only_tumor = np.where(self.tumor_mask, self.inner, -1.0)
        self.touch_tumor = grey_dilation(only_tumor, footprint=inside, structure=ball)
        self.slope = np.gradient(self.touch, CELL)

    def sample(self, table, xy):
        idx = (np.atleast_2d(xy) - self.center + self.half) / CELL
        return map_coordinates(table, idx.T, order=1, mode="nearest")

    def skin(self, xy):
        dx = np.atleast_2d(xy)[:, 0] - self.center[0]
        return MUSCLE_Z + LAYERS - dx**2 / (2 * CURVE_RADIUS)

    def force(self, xy, z, depth):
        """Axial force on a tip at height z that has moved `depth` below the skin."""
        inner = self.sample(self.touch, xy)
        tumor = self.sample(self.touch_tumor, xy) >= inner - 1e-6
        stiff = np.where(tumor, K_TUMOR, K_MUSCLE)
        return K_SOFT * np.maximum(depth, 0) + stiff * np.maximum(inner - z, 0)

    def scan(self, height, rng, spacing=0.0005):
        """Depth-camera points of a surface over the authors' phantom box."""
        low, high = sc.BBOX_PHANTOM.min(axis=0)[:2], sc.BBOX_PHANTOM.max(axis=0)[:2]
        gx, gy = np.meshgrid(*(np.arange(low[i], high[i], spacing) for i in range(2)))
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        return np.column_stack([xy, height(xy) + rng.normal(0, CAMERA_NOISE, len(xy))])


def palpate(phantom, point, normal, rng):
    """One palpation as in exploration_policy_curved_with_force.py.

    Returns (positions at 50 Hz while points are collected, force at the switch, stiffness).
    """
    const = sc.PALP_CONST
    start = np.array(point, dtype=float)
    start[:2] += rng.normal(0, AIM_NOISE, 2)
    depths = np.arange(0, const.max_palp_disp + CONTACT_STEP / 2, CONTACT_STEP)
    path = start - depths[:, None] * normal
    forces = phantom.force(path[:, :2], path[:, 2], depths)
    forces = forces + rng.normal(0, FORCE_NOISE)
    hit = np.nonzero((forces >= const.max_Fz) | (depths >= const.max_palp_disp - 1e-9))[0][0]
    pos, force = path[hit].copy(), float(forces[hit])
    stiffness = force / (np.linalg.norm(pos - point) + 1e-6) / const.stiffness_normalization

    # Contour following: authors' oscillation; terminates at full depth or after max_cf_time.
    ends = np.full(2, const.angle_oscill)
    half = const.t_oscill / 2
    dt = 1 / const.ctrl_freq
    wave = [w["position"] for w in generate_joint_space_min_jerk(-ends, ends, half, dt)]
    wave += [w["position"] for w in generate_joint_space_min_jerk(ends, -ends, half, dt)]
    track = [pos.copy()]
    for step in range(int(const.max_cf_time * const.ctrl_freq)):
        if np.dot(pos - point, -normal) / const.max_palp_disp >= 1 - 1e-9:
            break
        slope = np.array([phantom.sample(g, pos[:2])[0] for g in phantom.slope])
        size = np.linalg.norm(slope)
        slope *= min(1.0, MAX_SLOPE / max(size, 1e-9))
        pos[:2] += (OSC_GAIN * wave[step % len(wave)] - SLIDE * slope) * dt
        # The tip rests where the axial force equals the switching force.
        inner = phantom.sample(phantom.touch, pos[:2])[0]
        tumor = phantom.sample(phantom.touch_tumor, pos[:2])[0] >= inner - 1e-6
        rest = const.max_Fz - K_SOFT * max(phantom.skin(pos[:2])[0] - inner, 0)
        pos[2] = inner - max(rest, 0) / (K_TUMOR if tumor else K_MUSCLE)
        track.append(pos.copy())
    pick = np.arange(0, len(track), const.ctrl_freq / 50).astype(int)
    points = np.array(track)[pick]
    return points + rng.normal(0, POS_NOISE, points.shape), force, stiffness
