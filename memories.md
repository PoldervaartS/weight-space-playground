# Memories

## 2026-12-01

- The MNIST playground uses a configurable CNN and direct weight edits; model
  structure and parameter shapes are sent to the LLM on its first request.
- Added separate `mnist-wsp-train` gradient-descent support. CNN and MLP
  checkpoints are state dicts loadable by the LLM weight-editing tools.
- Training excludes the deterministic 10,000-example validation split.
  `inspect_failing_example` reads only the training subset, so official test
  examples remain held out.
- All 18 unit tests passed; the LLM CLI and changed Python modules passed
  compile/help checks.
- Exploratory surgery on a five-epoch trained CNN reduced held-out validation
  errors from 190 to 168 (98.10% to 98.32%, 11.6% fewer errors) and reached
  98.49% on the final test set. This was not a controlled epoch or
  hyperparameter sweep.
