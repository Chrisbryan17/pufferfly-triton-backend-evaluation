# Verification — 23 December 2026

- Verified 17 archived source and test files against their original Git blob SHA-1s and Python AST parsing.
- Targeted credential, private-workspace identifier, URL, private-key, and network-import scan: no matches in the allowlist.
- Windows CPU test, Python 3.13.2, installed NumPy and PyTorch, CUDA unavailable: **6 passed** (reference backend with fake SDK and GPU-backend contract checks).
- The original synthetic GPU test was collected and **1 skipped** because CUDA was unavailable. No GPU kernel launch, compilation, hardware timing or numerical parity was tested.
- Initial pytest startup failed due to an unrelated globally installed pytest plugin's dependency mismatch. Re-run with plugin auto-loading disabled passed; no source or system packages were changed. The new pytest config registers the existing GPU marker.

No datasets, real fly connectome, weights or external service were accessed by these tests.
