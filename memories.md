# Memories

## 2026-12-01

- The MNIST playground uses a configurable CNN and direct weight edits; model
  structure and parameter shapes are sent to the LLM on its first request.
- Added immutable named checkpoint save/load tools under
  `artifacts/mnist_checkpoints/`; restore updates the active weights file and
  rejects incompatible architectures.
- All 13 unit tests passed; Python compilation passed.
