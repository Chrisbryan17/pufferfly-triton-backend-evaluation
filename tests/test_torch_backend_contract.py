import numpy as np
import pytest

from pufferfly.artifact import GraphArrays
from pufferfly.config import BrainConfig
from pufferfly.roles import Role


def test_torch_backend_requires_cuda():
    torch = pytest.importorskip("torch")
    from pufferfly.backends.torch_triton import TorchTritonBackend

    required_roles = (
        Role.ATTRACT_LEFT | Role.ATTRACT_RIGHT |
        Role.LOOM_LEFT | Role.LOOM_RIGHT |
        Role.DNA02_LEFT | Role.DNA02_RIGHT |
        Role.MOTOR_LEFT | Role.MOTOR_RIGHT
    )
    graph = GraphArrays(
        neuron_ids=np.array([1], dtype=np.uint64),
        row_ptr=np.array([0, 0], dtype=np.uint64),
        post=np.array([], dtype=np.uint32),
        weight=np.array([], dtype=np.uint32),
        nt_sign=np.array([1], dtype=np.int8),
        role_flags=np.array([int(required_roles)], dtype=np.uint32),
    )
    if torch.cuda.is_available():
        pytest.skip("CPU-only contract test")
    with pytest.raises(RuntimeError, match="CUDA"):
        TorchTritonBackend(graph=graph, batch_size=1)


def test_missing_required_role_only_allowed_when_control_declares_it():
    torch = pytest.importorskip("torch")
    from pufferfly.backends.torch_triton import TorchTritonBackend

    roles = (
        Role.ATTRACT_RIGHT | Role.LOOM_LEFT | Role.LOOM_RIGHT |
        Role.DNA02_LEFT | Role.DNA02_RIGHT | Role.MOTOR_LEFT | Role.MOTOR_RIGHT
    )
    flags = np.array([int(roles)], dtype=np.uint32)

    with pytest.raises(ValueError, match="ATTRACT_LEFT"):
        TorchTritonBackend._validate_required_roles(flags)
    TorchTritonBackend._validate_required_roles(flags, allow_missing_roles=(Role.ATTRACT_LEFT,))


def test_legacy_graph_derives_non_escape_descending_steering_roles():
    from pufferfly.backends.torch_triton import TorchTritonBackend

    flags = np.asarray([
        int(Role.DESCENDING_LEFT),
        int(Role.DESCENDING_RIGHT),
        int(Role.DESCENDING_LEFT | Role.DNP01),
        int(Role.DNA02_LEFT),
    ], dtype=np.uint32)
    prepared = TorchTritonBackend._prepare_steering_roles(flags)
    assert prepared[0] & int(Role.STEERING_LEFT)
    assert prepared[1] & int(Role.STEERING_RIGHT)
    assert not prepared[2] & int(Role.STEERING_LEFT)
    assert prepared[3] & int(Role.STEERING_LEFT)


def test_sparse_event_safety_limits_are_validated_before_backend_use():
    with pytest.raises(ValueError, match="max_event_edges_per_substep"):
        BrainConfig(max_event_edges_per_substep=0)
    with pytest.raises(ValueError, match="max_abs_synaptic_current_mv"):
        BrainConfig(max_abs_synaptic_current_mv=0.0)
    with pytest.raises(ValueError, match="soft_abs_synaptic_current_mv"):
        BrainConfig(soft_abs_synaptic_current_mv=0.0)

    calibrated = BrainConfig(
        max_event_edges_per_substep=8_000_000,
        max_abs_synaptic_current_mv=None,
        soft_abs_synaptic_current_mv=250.0,
    )
    assert calibrated.soft_abs_synaptic_current_mv == 250.0
    assert calibrated.max_abs_synaptic_current_mv is None

    from pufferfly.backends.torch_triton import TorchTritonBackend

    TorchTritonBackend._validate_event_edge_budget(10, 10)
    with pytest.raises(RuntimeError, match="edge budget exceeded"):
        TorchTritonBackend._validate_event_edge_budget(11, 10)
