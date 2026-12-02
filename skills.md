# Skills and Gotchas

- **[python] [mnist]** This project programs weights directly; do not add
  gradient training or optimizers.
- **[model] [checkpoints]** Keep model dimensions consistent when loading
  weights. Named checkpoints are immutable; loading one restores the active
  weights file.
- **[llm] [tools]** Function tool schemas are strict: require every property and
  set `additionalProperties` to `false`.
- **[data] [evaluation]** Use validation data during the tool loop; reserve the
  official test split for the final evaluation.
- **[testing] [uv]** Run tests with
  `uv run python -m unittest discover -s tests -v`.
