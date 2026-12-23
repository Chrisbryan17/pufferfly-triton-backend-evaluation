from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .base import BrainBackend
from pufferfly.artifact import GraphArtifact, GraphArrays
from pufferfly.config import BrainConfig
from pufferfly.motor import MotorActivity
from pufferfly.roles import Role
from pufferfly.sensory import SensoryDrive


class TorchTritonBackend(BrainBackend):
    """Batched CUDA MaleCNS simulator with Triton LIF + sparse event propagation.

    The graph is stored once on device. Dynamic state is [batch, neuron]. Sparse
    edge work is materialized only for neurons that fired in the current substep.
    """

    def __init__(
        self,
        graph: GraphArrays | GraphArtifact,
        *,
        batch_size: int,
        config: BrainConfig | None = None,
        device: str = "cuda",
        allow_missing_roles: Sequence[Role | str] | None = None,
    ):
        import torch

        if not torch.cuda.is_available() or not str(device).startswith("cuda"):
            raise RuntimeError("TorchTritonBackend requires an NVIDIA CUDA device")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.torch = torch
        self.device = torch.device(device)
        self.config = config or BrainConfig()
        arrays = graph.arrays(copy=False) if isinstance(graph, GraphArtifact) else graph.canonical()
        arrays.validate()
        if allow_missing_roles is None:
            metadata = graph.metadata if isinstance(graph, GraphArtifact) else {}
            control = metadata.get("control", {}) if isinstance(metadata, dict) else {}
            allow_missing_roles = control.get("disabled_required_roles", ())
        self.batch_size = int(batch_size)
        self.n = arrays.n
        self.e = arrays.e

        role_flags = self._prepare_steering_roles(arrays.role_flags)
        self.row_ptr = torch.as_tensor(np.asarray(arrays.row_ptr).astype(np.int64, copy=False), device=self.device)
        self.post = torch.as_tensor(np.asarray(arrays.post).astype(np.int64, copy=False), device=self.device)
        self.weight = torch.as_tensor(np.asarray(arrays.weight).astype(np.float32, copy=False), device=self.device)
        self.nt_sign = torch.as_tensor(np.asarray(arrays.nt_sign).astype(np.float32, copy=False), device=self.device)
        self.role_flags = torch.as_tensor(role_flags.astype(np.int32, copy=False), device=self.device)
        self._validate_required_roles(arrays.role_flags, allow_missing_roles=allow_missing_roles)

        shape = (self.batch_size, self.n)
        self.voltage = torch.full(shape, self.config.v_rest_mv, dtype=torch.float32, device=self.device)
        self.syn_current = torch.zeros(shape, dtype=torch.float32, device=self.device)
        # Integer event deltas make sparse propagation order-independent. The
        # next LIF integrate boundary converts the exact sum of weight*sign
        # into millivolts using the frozen synapse gain.
        self.event_delta = torch.zeros(shape, dtype=torch.int32, device=self.device)
        self.refractory = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.spikes = torch.zeros(shape, dtype=torch.uint8, device=self.device)
        self.motor_accum = torch.zeros((self.batch_size, 5), dtype=torch.int32, device=self.device)
        self._role_counts = self._build_role_counts(role_flags)
        # Per-backend-run safety telemetry.  ``reset()`` intentionally leaves
        # these counters intact because a single backend instance is reused
        # across all paired episodes in one smoke arm.
        self._substep_counter = 0
        self._max_event_edges_observed = 0
        self._event_edge_total = 0
        self._event_edge_observations = 0
        self._max_abs_synaptic_current_observed = 0.0
        self._soft_current_exceedance_count = 0
        self._first_soft_current_exceedance = None
        self._current_checks_performed = 0
        self._last_soft_current_check_substep = None
        self._guard_triggered = None

        self.mem_decay = math.exp(-self.config.dt_ms / self.config.tau_mem_ms)
        self.syn_decay = math.exp(-self.config.dt_ms / self.config.tau_syn_ms)


    @staticmethod
    def _prepare_steering_roles(role_flags) -> np.ndarray:
        """Materialize derived non-escape descending steering labels.

        Historical artifacts do not contain the derived bits, so the backend
        adds them in memory from the existing audited labels. New artifacts may
        carry the bits explicitly; those are preserved.
        """
        flags = np.array(role_flags, dtype=np.uint32, copy=True)
        for descending_role, dnp_role, dna02_role, steering_role in (
            (Role.DESCENDING_LEFT, Role.DNP01, Role.DNA02_LEFT, Role.STEERING_LEFT),
            (Role.DESCENDING_RIGHT, Role.DNP01, Role.DNA02_RIGHT, Role.STEERING_RIGHT),
        ):
            steering_bit = np.uint32(int(steering_role))
            if np.any(flags & steering_bit):
                continue
            descending = (flags & int(descending_role)) != 0
            non_escape = (flags & int(dnp_role)) == 0
            selected = descending & non_escape
            selected |= ((flags & int(dna02_role)) != 0) & non_escape
            flags[selected] |= steering_bit
        return flags

    @staticmethod
    def _validate_required_roles(role_flags, *, allow_missing_roles: Sequence[Role | str] = ()) -> None:
        required = (
            Role.ATTRACT_LEFT, Role.ATTRACT_RIGHT,
            Role.LOOM_LEFT, Role.LOOM_RIGHT,
            Role.DNA02_LEFT, Role.DNA02_RIGHT,
            Role.MOTOR_LEFT, Role.MOTOR_RIGHT,
        )
        allowed = {
            Role[name] if isinstance(name, str) else Role(name)
            for name in allow_missing_roles
        }
        invalid = allowed.difference(required)
        if invalid:
            raise ValueError("only required backend populations may be explicitly disabled")
        present = {
            role for role in required
            if np.any(np.asarray(role_flags) & int(role))
        }
        unexpected = allowed.intersection(present)
        if unexpected:
            raise ValueError("control metadata marks present roles as disabled")
        missing = [role.name for role in required if role not in present and role not in allowed]
        if missing:
            raise ValueError(
                "graph is missing required biological roles: " + ", ".join(missing) +
                ". Audit annotations and supply explicit role overrides; no arbitrary-neuron fallback is allowed."
            )

    @staticmethod
    def _build_role_counts(role_flags) -> dict[Role, int]:
        flags = np.asarray(role_flags)
        return {
            role: int(np.count_nonzero(flags & int(role)))
            for role in (Role.STEERING_LEFT, Role.STEERING_RIGHT, Role.MOTOR_LEFT, Role.MOTOR_RIGHT, Role.DNP01)
        }

    def reset(self, batch_indices=None) -> None:
        torch = self.torch
        if batch_indices is None:
            self.voltage.fill_(self.config.v_rest_mv)
            self.syn_current.zero_()
            self.event_delta.zero_()
            self.refractory.zero_()
            self.spikes.zero_()
            self.motor_accum.zero_()
            return
        idx = torch.as_tensor(batch_indices, dtype=torch.long, device=self.device).reshape(-1)
        self.voltage.index_fill_(0, idx, self.config.v_rest_mv)
        self.syn_current.index_fill_(0, idx, 0.0)
        self.event_delta.index_fill_(0, idx, 0)
        self.refractory.index_fill_(0, idx, 0.0)
        self.spikes.index_fill_(0, idx, 0)
        self.motor_accum.index_fill_(0, idx, 0)

    def telemetry(self) -> dict[str, object]:
        """Return bounded-run safety telemetry without changing simulation state."""
        return {
            "max_event_edges_per_substep": int(self._max_event_edges_observed),
            "mean_event_edges_per_substep": (
                float(self._event_edge_total / self._event_edge_observations)
                if self._event_edge_observations else 0.0
            ),
            "event_edge_total": int(self._event_edge_total),
            "event_edge_observations": int(self._event_edge_observations),
            "max_abs_synaptic_current_mv": float(self._max_abs_synaptic_current_observed),
            "soft_current_exceedance_count": int(self._soft_current_exceedance_count),
            "first_soft_current_exceedance": self._first_soft_current_exceedance,
            "soft_abs_synaptic_current_mv": self.config.soft_abs_synaptic_current_mv,
            "soft_current_check_interval_substeps": int(self.config.soft_current_check_interval_substeps),
            "current_checks_performed": int(self._current_checks_performed),
            "substeps_observed": int(self._substep_counter),
            "guard_triggered": self._guard_triggered,
        }

    def _sensory_tensor(self, drives: Sequence[SensoryDrive]):
        if len(drives) != self.batch_size:
            raise ValueError(f"expected {self.batch_size} sensory drives, got {len(drives)}")
        values = [
            [d.attract_left, d.attract_right, d.loom_left, d.loom_right]
            for d in drives
        ]
        return self.torch.tensor(values, dtype=self.torch.float32, device=self.device)

    def _propagate_sparse(self) -> None:
        torch = self.torch
        env, pre = torch.nonzero(self.spikes, as_tuple=True)
        self._event_edge_observations += 1
        if env.numel() == 0:
            return
        env = env.to(torch.int64)
        pre = pre.to(torch.int64)
        starts = self.row_ptr[pre]
        ends = self.row_ptr[pre + 1]
        counts = ends - starts
        event_edges = int(counts.sum().item())
        self._event_edge_total += event_edges
        self._max_event_edges_observed = max(self._max_event_edges_observed, event_edges)
        if (
            self.config.max_event_edges_per_substep is not None
            and event_edges > self.config.max_event_edges_per_substep
        ):
            self._guard_triggered = {
                "type": "max_event_edges_per_substep",
                "phase": "pre_propagation",
                "substep": int(self._substep_counter),
                "observed": event_edges,
                "limit": int(self.config.max_event_edges_per_substep),
            }
        self._validate_event_edge_budget(
            event_edges,
            self.config.max_event_edges_per_substep,
        )
        keep = counts > 0
        env = env[keep]
        pre = pre[keep]
        starts = starts[keep]
        counts = counts[keep]

        owner = torch.repeat_interleave(torch.arange(pre.numel(), device=self.device), counts)
        if owner.numel() == 0:
            return
        prefix = torch.cumsum(counts, dim=0) - counts
        local = torch.arange(owner.numel(), device=self.device, dtype=torch.int64) - torch.repeat_interleave(prefix, counts)
        event_edges = starts[owner] + local
        event_env = env[owner]
        event_pre = pre[owner]

        from pufferfly.kernels.lif_triton import launch_propagation
        launch_propagation(
            event_edges,
            event_env,
            event_pre,
            self.post,
            self.weight,
            self.nt_sign,
            self.event_delta.reshape(-1),
            n_neurons=self.n,
            synapse_gain=self.config.synapse_gain_mv,
        )
        self._check_synaptic_current_guard(phase="post_propagation")

    def _check_synaptic_current_guard(self, *, phase: str) -> None:
        # Avoid a full-device reduction and host synchronization for historical
        # unconstrained runs.  The CPU-side throughput profile identified this
        # reduction as a dominant instrumentation cost; bounded research runs
        # opt in through either the soft diagnostic or hard current limit.
        soft_limit = self.config.soft_abs_synaptic_current_mv
        hard_limit = self.config.max_abs_synaptic_current_mv
        if soft_limit is None and hard_limit is None:
            return
        hard_check = hard_limit is not None
        soft_check_due = (
            soft_limit is not None
            and self._substep_counter % self.config.soft_current_check_interval_substeps == 0
        )
        if not hard_check and not soft_check_due:
            return
        # A soft diagnostic sample at the same substep is sufficient after
        # propagation; avoid measuring the unchanged tensor twice. Hard limits
        # remain checked at both integration boundaries.
        if not hard_check and self._last_soft_current_check_substep == self._substep_counter:
            return
        max_abs = float(self.syn_current.abs().amax().item())
        self._current_checks_performed += 1
        if not hard_check:
            self._last_soft_current_check_substep = self._substep_counter
        self._max_abs_synaptic_current_observed = max(
            self._max_abs_synaptic_current_observed, max_abs
        )
        if soft_limit is not None and math.isfinite(max_abs) and max_abs > soft_limit:
            self._soft_current_exceedance_count += 1
            if self._first_soft_current_exceedance is None:
                self._first_soft_current_exceedance = {
                    "phase": phase,
                    "substep": int(self._substep_counter),
                    "observed": max_abs,
                    "limit": float(soft_limit),
                }
        # Non-finite current is always a hard safety violation, even when a
        # finite hard threshold is intentionally left unset during CPU-side
        # guard calibration.
        if not math.isfinite(max_abs) or (hard_limit is not None and max_abs > hard_limit):
            self._guard_triggered = {
                "type": "max_abs_synaptic_current_mv",
                "phase": phase,
                "substep": int(self._substep_counter),
                "observed": max_abs,
                "limit": float(hard_limit) if hard_limit is not None else None,
            }
            raise RuntimeError(
                "sparse-event synaptic-current guard exceeded: "
                f"max_abs_mv={max_abs!r} limit_mv={hard_limit!r} phase={phase} "
                f"substep={self._substep_counter}"
            )

    @staticmethod
    def _validate_event_edge_budget(event_edges: int, budget: int | None) -> None:
        if event_edges < 0:
            raise ValueError("event edge count must be nonnegative")
        if budget is not None and event_edges > budget:
            raise RuntimeError(
                "sparse-event edge budget exceeded: "
                f"event_edges={event_edges} limit={budget}"
            )

    def _integrate(self, sensory_tensor) -> None:
        from pufferfly.kernels.lif_triton import launch_lif
        launch_lif(
            self.voltage.reshape(-1),
            self.syn_current.reshape(-1),
            self.event_delta.reshape(-1),
            self.refractory.reshape(-1),
            self.spikes.reshape(-1),
            self.role_flags,
            sensory_tensor,
            self.motor_accum,
            n_neurons=self.n,
            mem_decay=self.mem_decay,
            syn_decay=self.syn_decay,
            dt_ms=self.config.dt_ms,
            v_rest=self.config.v_rest_mv,
            v_reset=self.config.v_reset_mv,
            threshold=self.config.threshold_mv,
            refractory_ms=self.config.refractory_ms,
            sensory_gain=self.config.sensory_gain_mv,
            synapse_gain=self.config.synapse_gain_mv,
            roles={
                "ATTRACT_LEFT": int(Role.ATTRACT_LEFT),
                "ATTRACT_RIGHT": int(Role.ATTRACT_RIGHT),
                "LOOM_LEFT": int(Role.LOOM_LEFT),
                "LOOM_RIGHT": int(Role.LOOM_RIGHT),
                "STEERING_LEFT": int(Role.STEERING_LEFT),
                "STEERING_RIGHT": int(Role.STEERING_RIGHT),
                "MOTOR_LEFT": int(Role.MOTOR_LEFT),
                "MOTOR_RIGHT": int(Role.MOTOR_RIGHT),
                "DNP01": int(Role.DNP01),
            },
        )
        self._check_synaptic_current_guard(phase="post_integrate")

    def step_batch(self, drives: Sequence[SensoryDrive], *, world_dt_ms: float | None = None):
        dt = self.config.world_dt_ms if world_dt_ms is None else float(world_dt_ms)
        substeps = int(round(dt / self.config.dt_ms))
        if abs(substeps * self.config.dt_ms - dt) > 1e-9:
            raise ValueError("world_dt_ms must be divisible by brain dt")
        sensory_tensor = self._sensory_tensor(drives)
        self.motor_accum.zero_()
        for _ in range(substeps):
            self._substep_counter += 1
            self._integrate(sensory_tensor)
            self._propagate_sparse()
        return self.motor_activity_batch(dt)

    def _motor_rate(self, channel: int, role: Role, world_dt_ms: float):
        population = self._role_counts[role]
        if population <= 0:
            return self.torch.zeros(self.batch_size, dtype=self.torch.float32, device=self.device)
        rate = self.motor_accum[:, channel].to(self.torch.float32) * (1000.0 / (world_dt_ms * population))
        # The kernel stores spike counts; enforce the public rate contract at
        # the readout boundary so raw accumulator values cannot leak into the
        # decoder or into behavioral telemetry.
        return rate.clamp(min=0.0, max=float(self.config.max_rate_hz))

    def motor_activity_batch(self, world_dt_ms: float):
        return {
            "dna02_left_hz": self._motor_rate(0, Role.STEERING_LEFT, world_dt_ms),
            "dna02_right_hz": self._motor_rate(1, Role.STEERING_RIGHT, world_dt_ms),
            "motor_left_hz": self._motor_rate(2, Role.MOTOR_LEFT, world_dt_ms),
            "motor_right_hz": self._motor_rate(3, Role.MOTOR_RIGHT, world_dt_ms),
            "dnp01_hz": self._motor_rate(4, Role.DNP01, world_dt_ms),
        }

    def step(self, sensory: SensoryDrive, *, world_dt_ms: float) -> MotorActivity:
        if self.batch_size != 1:
            raise ValueError("step() is only valid for batch_size=1; use step_batch()")
        rates = self.step_batch([sensory], world_dt_ms=world_dt_ms)
        value = lambda key: float(rates[key][0].item())
        return MotorActivity(
            value("dna02_left_hz"),
            value("dna02_right_hz"),
            value("motor_left_hz"),
            value("motor_right_hz"),
            value("dnp01_hz"),
        )
