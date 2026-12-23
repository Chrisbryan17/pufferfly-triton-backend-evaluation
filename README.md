# PufferFly — Triton sparse-event backend evaluation

Source-available research-engineering excerpt from a historical PufferFly implementation. The backend models batched leaky-integrate-and-fire state and sparse synaptic event propagation using PyTorch and Triton. It separates the graph from dynamic per-environment state; sparse integer event deltas are accumulated then converted to synaptic current at the next integration boundary. This is a code evaluation subset, not a biological simulation validation or performance claim.

## Evaluate

Install NumPy, pytest and PyTorch in a local environment. The GPU path additionally requires a compatible CUDA-enabled PyTorch and Triton installation. No datasets or model weights are included.

```sh
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_reference_backend.py tests/test_torch_backend_contract.py
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_torch_gpu.py
```

The second command runs a synthetic two-neuron GPU test when hardware is available; it is skipped otherwise. GPU compilation, performance, numerical parity and biological fidelity have **not** been verified for this release. Integer accumulation does not imply safety for arbitrarily large weights or event sums; the hardware/runtime bounds need separate validation.

See `VERIFICATION.md` and `SOURCE-MANIFEST.json`. For a separately reviewed CPU sparse-event subset, see [PufferFly sparse event evaluation](https://github.com/Chrisbryan17/pufferfly-sparse-event-evaluation).

This repository is source-available under the evaluation-only license; it is not an open-source release under an OSI-approved license.
