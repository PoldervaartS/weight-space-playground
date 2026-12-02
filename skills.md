# Skills and Gotchas

- **[python] [mnist]** This project programs weights directly; do not add
  gradient training or optimizers.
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
- **[testing] [uv]** Run tests with
  `uv run python -m unittest discover -s tests -v`.
