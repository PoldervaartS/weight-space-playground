# Weight-Space Playground

Experiments in treating neural-network weights as a program to inspect and
write. The first experiment is a small MNIST classifier whose weights are
authored directly in Python; there is no optimizer, gradient descent, or
training loop. The experiment is inspired by the
[weight-space programming article](https://rikiyat.github.io/blog/weight-space-programming/),
which presents this as a concept rather than a specific optimization method.

## MNIST weight-writing experiment

The model is a configurable CNN: `conv1 -> ReLU -> max pool -> conv2 -> ReLU ->
flatten -> fc1 -> ReLU -> 10-class classifier`. Edit
[`src/weight_space_playground/weight_program.py`](src/weight_space_playground/weight_program.py)
to change the tensors returned by `build_weights()`. The defaults use 4 and 8
convolution channels and 32 `fc1` features. Set `--conv1-channels`,
`--conv2-channels`, and `--fc1-features` to change those dimensions.

Install dependencies and evaluate against a held-out portion of the MNIST
training split:

```powershell
uv sync
uv run mnist-wsp
```

The first run downloads MNIST through `torchvision.datasets.MNIST` into `data/`.
Evaluation downloads only the selected split. Use a smaller sample for faster
iterations:

```powershell
uv run mnist-wsp --max-examples 1000
```

After making weight edits, use the validation split to iterate. Evaluate on
the official test split only when you are ready to report a final result:

```powershell
uv run mnist-wsp --split test --weights-file artifacts/mnist_cnn_weights.pt
```

The starting weights are all zero, so the initial predictions are a
non-learning baseline. The validation split is selected deterministically
from the training data; it is not used to update weights automatically.

## OpenAI tool-calling experiment

The `weight_space_playground.llm` package uses the OpenAI Responses API and
strict function tools. It provides tools to inspect the model, read or directly
write weight slices, evaluate overall and per-digit validation accuracy, and
inspect one validation example's pixels and layer activations by true digit
label. Save immutable named checkpoints with `save_model_checkpoint` before
risky edits; if validation performance drops, `load_model_checkpoint` restores
the saved weights and updates the active weights file. Checkpoints are stored in
`artifacts/mnist_checkpoints/` and must match the configured model dimensions.
Evaluation reports the worst-performing digits first. PyTorch FX derives
the configured model's layer output shapes and parameter counts; this
description is included in the first model request and returned by
`inspect_model`. Weight edits are saved to
`artifacts/mnist_cnn_weights.pt`; they are not produced by a training loop.

Set an API key in the shell, then give the model an explicit task and model ID:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
uv run mnist-wsp-llm --model <model-id> "Inspect the model and try to improve its validation accuracy by directly editing its weights."
```

Use the same CNN size flags for both commands when loading a checkpoint made
with a non-default configuration.

The API key is read by the OpenAI SDK from `OPENAI_API_KEY`; do not put it in
source files. Tool calling follows the
[OpenAI function-calling guide](https://developers.openai.com/api/docs/guides/function-calling).
The loop is bounded by `--max-tool-rounds`; tools only expose validation data.
Each run writes a structured JSONL path trace under `artifacts/tool-traces/`,
including response steps, tool names, arguments, results, and errors. Use
`--trace-file path\to\trace.jsonl` to choose a specific new log file; existing
files are not overwritten. The console also shows response progress, invoked
tool names, and evaluation scores.
After the model returns its final response, the CLI runs one evaluation on the
official test split and reports overall and per-digit scores.
