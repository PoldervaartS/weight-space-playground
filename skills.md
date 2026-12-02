# Skills and Gotchas

- **[python] [mnist]** Keep direct-weight editing and gradient-descent training
  separate. The LLM weight-editing workflow must not introduce optimizers or
  training loops; use `mnist-wsp-train` for backpropagation.
- **[llm] [tools]** Function tool schemas are strict: require every property and
  set `additionalProperties` to `false`. Tool definitions are part of the
  agent's instructions and strongly affect tool selection and argument quality:
  describe each tool's purpose, when to use it, parameter meanings, return
  values, and constraints. Add concise valid examples for complex or recurring
  input-format mistakes, but avoid excessive examples because they can hurt
  reasoning-model performance. In this project, `write_weight_slices` accepts
  multiple parameter ranges per call; explain its zero-based flattened offsets
  and batch format, and encourage batching related edits.
- **[data] [evaluation]** Use validation data for evaluation and the training
  subset for failure-example inspection; reserve the official test split for
  final evaluation.
- **[data] [splits]** Training examples exclude the deterministic 10,000-example
  validation subset. `make_train_dataloader` is the appropriate data source
  for fine-tuning examples; never route `inspect_failing_example` to test data.
- **[training] [checkpoints]** Trained checkpoints are standard state dicts
  compatible with `MnistWeightTools`. Preserve the architecture and `fc1`
  feature count when loading a checkpoint for surgical LLM edits.
- **[testing] [uv]** Run tests with
  `uv run python -m unittest discover -s tests -v`.
