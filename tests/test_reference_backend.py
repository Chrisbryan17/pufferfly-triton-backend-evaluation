from types import SimpleNamespace
import numpy as np

from pufferfly.backends.reference import ReferenceFlyBrainBackend
from pufferfly.sensory import SensoryDrive


class FakeSense:
    def __init__(self):
        self.levels = {}

    def vision(self, *, left, right):
        self.levels["vision.left"] = left
        self.levels["vision.right"] = right

    def smell(self, *, channel, intensity):
        self.levels["smell.all"] = intensity


class FakeSDKBrain:
    def __init__(self):
        self.sense = FakeSense()
        self.engine = SimpleNamespace(time_ms=0.0)
        self.calls = []

    def step(self, ms=10):
        self.calls.append(ms)
        self.engine.time_ms += ms
        return self

    def output(self, name="descending"):
        return {
            "left_rate_hz": 10.0,
            "right_rate_hz": 30.0,
            "mean_rate_hz": 20.0,
        }

    def activity(self, **kwargs):
        return {"neuron_ids": [], "rates_hz": []}


class FakeLegacyBrain:
    def __init__(self):
        self.injections = []

    def cells(self, names):
        return [7, 9] if "LC4" in names else []

    def step(self, eye_drive=None, inject=()):
        self.injections.append((eye_drive, list(inject)))

    def activity(self):
        return {}


def test_reference_backend_drives_public_sdk_without_action_bypass():
    brain = FakeSDKBrain()
    backend = ReferenceFlyBrainBackend(brain=brain, brain_dt_ms=2.0)
    motor = backend.step(SensoryDrive(0.8, 0.2, 0.5, 0.1), world_dt_ms=20.0)
    assert brain.calls == [2.0] * 10
    assert brain.sense.levels["smell.all"] == 0.5
    assert motor.dna02_right_hz >= motor.dna02_left_hz


def test_reference_backend_uses_pair_iterable_for_legacy_injection_api():
    brain = FakeLegacyBrain()
    backend = ReferenceFlyBrainBackend(brain=brain, brain_dt_ms=2.0)
    backend.step(SensoryDrive(0.8, 0.2, 0.5, 0.1), world_dt_ms=4.0)
    assert brain.injections == [
        (None, [(7, 0.3), (9, 0.3)]),
        (None, [(7, 0.3), (9, 0.3)]),
    ]
