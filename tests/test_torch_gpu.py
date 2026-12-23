import numpy as np
import pytest

from pufferfly.artifact import GraphArrays
from pufferfly.roles import Role
from pufferfly.sensory import SensoryDrive

pytestmark = pytest.mark.gpu


def graph_fixture():
    # sensory neuron 0 excites DNa02-right neuron 1.
    return GraphArrays(
        neuron_ids=np.array([1, 2], dtype=np.uint64),
        row_ptr=np.array([0, 1, 1], dtype=np.uint64),
        post=np.array([1], dtype=np.uint32),
        weight=np.array([5000], dtype=np.uint32),
        nt_sign=np.array([1, 1], dtype=np.int8),
        role_flags=np.array([
            int(Role.ATTRACT_LEFT | Role.ATTRACT_RIGHT | Role.LOOM_LEFT | Role.LOOM_RIGHT),
            int(Role.DNA02_LEFT | Role.DNA02_RIGHT | Role.MOTOR_LEFT | Role.MOTOR_RIGHT | Role.DNP01),
        ], dtype=np.uint32),
    )


def test_gpu_backend_keeps_batch_state_separate():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from pufferfly.backends.torch_triton import TorchTritonBackend

    backend = TorchTritonBackend(graph_fixture(), batch_size=2)
    rates = backend.step_batch([
        SensoryDrive(1, 0, 0, 0),
        SensoryDrive(0, 0, 0, 0),
    ])
    assert rates["dna02_right_hz"][0] >= rates["dna02_right_hz"][1]
