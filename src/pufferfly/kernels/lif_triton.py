from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def lif_integrate_kernel(
    voltage_ptr,
    syn_current_ptr,
    event_delta_ptr,
    refractory_ptr,
    spikes_ptr,
    role_flags_ptr,
    sensory_ptr,
    motor_accum_ptr,
    n_neurons: tl.constexpr,
    total_cells,
    mem_decay,
    syn_decay,
    dt_ms,
    v_rest,
    v_reset,
    threshold,
    refractory_ms,
    sensory_gain,
    synapse_gain,
    ROLE_ATTRACT_LEFT: tl.constexpr,
    ROLE_ATTRACT_RIGHT: tl.constexpr,
    ROLE_LOOM_LEFT: tl.constexpr,
    ROLE_LOOM_RIGHT: tl.constexpr,
    ROLE_STEERING_LEFT: tl.constexpr,
    ROLE_STEERING_RIGHT: tl.constexpr,
    ROLE_MOTOR_LEFT: tl.constexpr,
    ROLE_MOTOR_RIGHT: tl.constexpr,
    ROLE_DNP01: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total_cells
    neuron = offsets % n_neurons
    env = offsets // n_neurons

    v = tl.load(voltage_ptr + offsets, mask=mask, other=v_rest).to(tl.float32)
    syn = tl.load(syn_current_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    event_delta = tl.load(event_delta_ptr + offsets, mask=mask, other=0).to(tl.float32)
    tl.store(event_delta_ptr + offsets, 0, mask=mask)
    refr = tl.load(refractory_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    roles = tl.load(role_flags_ptr + neuron, mask=mask, other=0).to(tl.int32)

    s0 = tl.load(sensory_ptr + env * 4 + 0, mask=mask, other=0.0)
    s1 = tl.load(sensory_ptr + env * 4 + 1, mask=mask, other=0.0)
    s2 = tl.load(sensory_ptr + env * 4 + 2, mask=mask, other=0.0)
    s3 = tl.load(sensory_ptr + env * 4 + 3, mask=mask, other=0.0)

    drive = tl.zeros((BLOCK,), dtype=tl.float32)
    drive += tl.where((roles & ROLE_ATTRACT_LEFT) != 0, s0, 0.0)
    drive += tl.where((roles & ROLE_ATTRACT_RIGHT) != 0, s1, 0.0)
    drive += tl.where((roles & ROLE_LOOM_LEFT) != 0, s2, 0.0)
    drive += tl.where((roles & ROLE_LOOM_RIGHT) != 0, s3, 0.0)
    drive *= sensory_gain

    # Propagation accumulates integer weight*sign deltas. Integer atomics are
    # associative, so this conversion at the next integrate boundary removes
    # the float-atomic ordering nondeterminism that made independent replay
    # runs diverge while preserving the same synaptic gain and update timing.
    syn_new = syn * syn_decay + event_delta * synapse_gain
    refr_new = tl.maximum(refr - dt_ms, 0.0)
    available = refr <= 0.0
    v_candidate = v_rest + (v - v_rest) * mem_decay + syn_new + drive
    v_candidate = tl.where(available, v_candidate, v_reset)
    fired = available & (v_candidate >= threshold)
    v_new = tl.where(fired, v_reset, v_candidate)
    refr_new = tl.where(fired, refractory_ms, refr_new)

    tl.store(voltage_ptr + offsets, v_new, mask=mask)
    tl.store(syn_current_ptr + offsets, syn_new, mask=mask)
    tl.store(refractory_ptr + offsets, refr_new, mask=mask)
    tl.store(spikes_ptr + offsets, fired.to(tl.uint8), mask=mask)

    fire_i = fired.to(tl.int32)
    tl.atomic_add(motor_accum_ptr + env * 5 + 0, fire_i * ((roles & ROLE_STEERING_LEFT) != 0), mask=mask & fired)
    tl.atomic_add(motor_accum_ptr + env * 5 + 1, fire_i * ((roles & ROLE_STEERING_RIGHT) != 0), mask=mask & fired)
    tl.atomic_add(motor_accum_ptr + env * 5 + 2, fire_i * ((roles & ROLE_MOTOR_LEFT) != 0), mask=mask & fired)
    tl.atomic_add(motor_accum_ptr + env * 5 + 3, fire_i * ((roles & ROLE_MOTOR_RIGHT) != 0), mask=mask & fired)
    tl.atomic_add(motor_accum_ptr + env * 5 + 4, fire_i * ((roles & ROLE_DNP01) != 0), mask=mask & fired)


@triton.jit
def propagate_events_kernel(
    event_edge_ptr,
    event_env_ptr,
    post_ptr,
    weight_ptr,
    pre_sign_ptr,
    event_pre_ptr,
    event_delta_ptr,
    n_neurons: tl.constexpr,
    num_events,
    synapse_gain,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_events
    edge = tl.load(event_edge_ptr + offsets, mask=mask, other=0).to(tl.int64)
    env = tl.load(event_env_ptr + offsets, mask=mask, other=0).to(tl.int64)
    pre = tl.load(event_pre_ptr + offsets, mask=mask, other=0).to(tl.int64)
    post = tl.load(post_ptr + edge, mask=mask, other=0).to(tl.int64)
    weight = tl.load(weight_ptr + edge, mask=mask, other=0).to(tl.int32)
    sign = tl.load(pre_sign_ptr + pre, mask=mask, other=0).to(tl.int32)
    value = weight * sign
    target = env * n_neurons + post
    tl.atomic_add(event_delta_ptr + target, value, mask=mask)


def launch_lif(
    voltage,
    syn_current,
    event_delta,
    refractory,
    spikes,
    role_flags,
    sensory,
    motor_accum,
    *,
    n_neurons: int,
    mem_decay: float,
    syn_decay: float,
    dt_ms: float,
    v_rest: float,
    v_reset: float,
    threshold: float,
    refractory_ms: float,
    sensory_gain: float,
    synapse_gain: float,
    roles: dict[str, int],
) -> None:
    total = voltage.numel()
    grid = (triton.cdiv(total, 256),)
    lif_integrate_kernel[grid](
        voltage,
        syn_current,
        event_delta,
        refractory,
        spikes,
        role_flags,
        sensory,
        motor_accum,
        n_neurons=n_neurons,
        total_cells=total,
        mem_decay=mem_decay,
        syn_decay=syn_decay,
        dt_ms=dt_ms,
        v_rest=v_rest,
        v_reset=v_reset,
        threshold=threshold,
        refractory_ms=refractory_ms,
        sensory_gain=sensory_gain,
        synapse_gain=synapse_gain,
        ROLE_ATTRACT_LEFT=roles["ATTRACT_LEFT"],
        ROLE_ATTRACT_RIGHT=roles["ATTRACT_RIGHT"],
        ROLE_LOOM_LEFT=roles["LOOM_LEFT"],
        ROLE_LOOM_RIGHT=roles["LOOM_RIGHT"],
        ROLE_STEERING_LEFT=roles["STEERING_LEFT"],
        ROLE_STEERING_RIGHT=roles["STEERING_RIGHT"],
        ROLE_MOTOR_LEFT=roles["MOTOR_LEFT"],
        ROLE_MOTOR_RIGHT=roles["MOTOR_RIGHT"],
        ROLE_DNP01=roles["DNP01"],
        BLOCK=256,
    )


def launch_propagation(
    event_edges,
    event_env,
    event_pre,
    post,
    weight,
    pre_sign,
    event_delta,
    *,
    n_neurons: int,
    synapse_gain: float,
) -> None:
    num_events = event_edges.numel()
    if num_events == 0:
        return
    grid = (triton.cdiv(num_events, 256),)
    propagate_events_kernel[grid](
        event_edges,
        event_env,
        post,
        weight,
        pre_sign,
        event_pre,
        event_delta,
        n_neurons=n_neurons,
        num_events=num_events,
        synapse_gain=synapse_gain,
        BLOCK=256,
    )
