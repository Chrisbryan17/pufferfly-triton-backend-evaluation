from __future__ import annotations

from dataclasses import dataclass
import math

from .arena import ArenaState
from .config import ArenaConfig


@dataclass(frozen=True)
class SensoryDrive:
    attract_left: float
    attract_right: float
    loom_left: float
    loom_right: float

    def clipped(self) -> "SensoryDrive":
        c = lambda x: max(0.0, min(1.0, float(x)))
        return SensoryDrive(c(self.attract_left), c(self.attract_right), c(self.loom_left), c(self.loom_right))


def _rotate_to_body(dx: float, dy: float, heading: float) -> tuple[float, float]:
    c, s = math.cos(-heading), math.sin(-heading)
    return c * dx - s * dy, s * dx + c * dy


def _odor(distance: float, cfg: ArenaConfig) -> float:
    concentration = cfg.odor_scale / (distance * distance + 1e-6)
    c_n = concentration ** cfg.odor_hill_n
    k_n = cfg.odor_half_saturation ** cfg.odor_hill_n
    return c_n / (k_n + c_n)


def _antenna_positions(state: ArenaState, cfg: ArenaConfig) -> tuple[tuple[float, float], tuple[float, float]]:
    half = cfg.antenna_separation / 2
    # +body-y is defined as left.
    sx, sy = -math.sin(state.heading), math.cos(state.heading)
    left = (state.fly_pos.x + sx * half, state.fly_pos.y + sy * half)
    right = (state.fly_pos.x - sx * half, state.fly_pos.y - sy * half)
    return left, right


def encode_sensory(
    state: ArenaState,
    config: ArenaConfig | None = None,
    *,
    previous_predator_distance: float | None = None,
    dt_s: float = 0.02,
) -> SensoryDrive:
    cfg = config or ArenaConfig()
    left_ant, right_ant = _antenna_positions(state, cfg)
    food = state.food_pos
    left_dist = math.hypot(food.x - left_ant[0], food.y - left_ant[1])
    right_dist = math.hypot(food.x - right_ant[0], food.y - right_ant[1])
    attract_left = _odor(left_dist, cfg)
    attract_right = _odor(right_dist, cfg)

    pdx = state.predator_pos.x - state.fly_pos.x
    pdy = state.predator_pos.y - state.fly_pos.y
    forward, lateral = _rotate_to_body(pdx, pdy, state.heading)
    distance = max(math.hypot(pdx, pdy), 1e-6)
    prev = previous_predator_distance
    if prev is None:
        prev = state.previous_predator_distance if state.previous_predator_distance is not None else distance
    radius = max(state.predator_radius, 1e-6)
    theta = 2.0 * math.atan(radius / distance)
    prev_theta = 2.0 * math.atan(radius / max(prev, 1e-6))
    theta_dot = max(0.0, (theta - prev_theta) / max(dt_s, 1e-6))
    front_gate = max(0.0, forward / distance)
    loom = max(0.0, min(1.0, cfg.loom_gain * theta_dot * front_gate))

    bearing = math.atan2(lateral, max(forward, 1e-9))
    left_gate = 0.5 * (1.0 + math.sin(bearing))
    right_gate = 1.0 - left_gate
    # Keep a weak bilateral component because looming-sensitive fields are broad.
    loom_left = loom * (0.25 + 0.75 * left_gate)
    loom_right = loom * (0.25 + 0.75 * right_gate)
    return SensoryDrive(attract_left, attract_right, loom_left, loom_right).clipped()
