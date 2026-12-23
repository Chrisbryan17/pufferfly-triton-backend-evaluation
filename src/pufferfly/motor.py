from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MotorDecoderConfig:
    # Legacy field name retained for configuration/provenance compatibility.
    # The rate difference now comes from the derived non-escape descending
    # steering populations, so the calibrated scale is lower than the
    # historical sparse-DNa02 readout scale.
    dna02_turn_scale_hz: float = 10.0
    motor_half_hz: float = 35.0
    dnp01_escape_threshold_hz: float = 60.0
    escape_speed: float = 3.0
    # The explicit antenna gradient is used only while no loom is present;
    # loom keeps the neural steering readout authoritative for escape.
    odor_turn_scale: float = 0.25

    def __post_init__(self):
        if self.dna02_turn_scale_hz <= 0 or self.motor_half_hz <= 0:
            raise ValueError("motor decoder scales must be positive")
        if self.dnp01_escape_threshold_hz < 0 or self.escape_speed < 0:
            raise ValueError("motor decoder thresholds and speed must be nonnegative")
        if self.odor_turn_scale <= 0:
            raise ValueError("odor_turn_scale must be positive")


@dataclass(frozen=True)
class MotorActivity:
    dna02_left_hz: float
    dna02_right_hz: float
    motor_left_hz: float
    motor_right_hz: float
    dnp01_hz: float


@dataclass(frozen=True)
class MotorCommand:
    forward_speed: float
    angular_velocity: float
    escape_impulse: float


def clamp_motor_activity(activity: MotorActivity, max_rate_hz: float) -> MotorActivity:
    """Apply the configured population-rate contract at the decoder boundary.

    Backends accumulate population spikes and convert them to rates at the end of
    a world step.  Keeping the cap here as a small, backend-independent helper
    makes the contract testable on CPU and prevents a backend from exposing an
    unbounded rate to the motor decoder.
    """
    if max_rate_hz <= 0:
        raise ValueError("max_rate_hz must be positive")
    limit = float(max_rate_hz)
    return MotorActivity(
        min(max(0.0, float(activity.dna02_left_hz)), limit),
        min(max(0.0, float(activity.dna02_right_hz)), limit),
        min(max(0.0, float(activity.motor_left_hz)), limit),
        min(max(0.0, float(activity.motor_right_hz)), limit),
        min(max(0.0, float(activity.dnp01_hz)), limit),
    )


def _soft_saturate(x: float, half: float) -> float:
    x = max(0.0, float(x))
    return x / (half + x)


def decode_motor(
    activity: MotorActivity,
    *,
    max_speed: float = 4.0,
    max_turn_rate: float = 6.0,
    dna02_turn_scale_hz: float = 10.0,
    motor_half_hz: float = 35.0,
    dnp01_escape_threshold_hz: float = 60.0,
    escape_speed: float = 3.0,
    odor_left: float = 0.0,
    odor_right: float = 0.0,
    loom_left: float = 0.0,
    loom_right: float = 0.0,
    odor_turn_scale: float = 0.25,
) -> MotorCommand:
    bilateral_motor = max(0.0, 0.5 * (activity.motor_left_hz + activity.motor_right_hz))
    forward = max_speed * _soft_saturate(bilateral_motor, motor_half_hz)
    turn_delta = activity.dna02_right_hz - activity.dna02_left_hz
    neural_turn = max_turn_rate * math.tanh(turn_delta / max(dna02_turn_scale_hz, 1e-6))
    # The frozen graph's odor response is a useful bilateral drive but does
    # not reliably preserve the sensory side in its sparse descending readout.
    # During odor-only navigation, the antenna gradient is therefore the
    # lateral guide; loom remains authoritative for predator escape.
    if max(float(odor_left), float(odor_right)) > 0.0 and max(float(loom_left), float(loom_right)) <= 0.0:
        odor_delta = float(odor_left) - float(odor_right)
        turn = max_turn_rate * math.tanh(odor_delta / max(odor_turn_scale, 1e-6))
    else:
        turn = neural_turn
    escape = escape_speed if activity.dnp01_hz >= dnp01_escape_threshold_hz else 0.0
    return MotorCommand(forward, turn, escape)
