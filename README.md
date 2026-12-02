# Weight-Space Playground

Experiments in treating neural-network weights as a program to inspect and
write. The direct-weight experiment uses a small MNIST classifier whose
weights are authored directly in Python, without an optimizer or training
loop. A separate command also supports conventional gradient-descent training
so its saved weights can be loaded and hand-tuned. The direct-weight
experiment is inspired by the
[weight-space programming article](https://rikiyat.github.io/blog/weight-space-programming/),
which presents this as a concept rather than a specific optimization method.

## MNIST weight-writing experiment

The model is a configurable CNN: `conv1 -> ReLU -> max pool -> conv2 -> ReLU ->
flatten -> fc1 -> ReLU -> 10-class classifier`. Edit
[`src/weight_space_playground/weight_program.py`](src/weight_space_playground/weight_program.py)
to change the tensors returned by `build_weights()`. The defaults use 4 and 8
convolution channels and 4 `fc1` features. The CLI exposes `--fc1-features`;
change the convolution channel defaults in `MnistModelConfig` in
[`src/weight_space_playground/model.py`](src/weight_space_playground/model.py)
directly when you want to alter the CNN width.
Both the evaluator and LLM runner also support `--architecture mlp`, a
fully connected `784 -> hidden -> 10` network with a ReLU hidden layer. Its
hidden width is set by `--fc1-features`.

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

## Gradient-descent training

Train the configurable CNN (the default) with Adam and cross-entropy loss:

```powershell
uv run mnist-wsp-train
```

By default, training runs for five epochs and writes a state-dict checkpoint
to `artifacts/mnist_cnn_trained_weights.pt`. The training loader excludes the
same deterministic 10,000-example validation split used by the evaluator.
The training command defaults to 128 `fc1` features.
Choose the MLP or adjust the hidden width, training duration, batch size, and
learning rate with options such as:

```powershell
uv run mnist-wsp-train --architecture mlp --fc1-features 128 --epochs 5
```

The saved weights can be handed to the LLM weight-editing workflow. Keep the
architecture and hidden width the same as when training:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
uv run mnist-wsp-llm --model <model-id> `
  --weights-file artifacts/mnist_cnn_trained_weights.pt --fc1-features 128 `
  "Inspect the trained model and improve its weights."
```

## OpenAI tool-calling experiment

The `weight_space_playground.llm` package uses the OpenAI Responses API and
strict function tools. It provides tools to inspect the model, read any
in-bounds number of weight values, write arbitrary-sized batches
across multiple parameters, evaluate overall and per-digit validation accuracy,
and inspect one validation example's pixels and layer activations by true digit
label. Evaluation reports the worst-performing digits first. PyTorch FX derives
the configured model's layer output shapes and parameter counts; this
description is included in the first model request and returned by
`inspect_model`. Weight edits are saved to
an architecture-specific file (`artifacts/mnist_cnn_weights.pt` or
`artifacts/mnist_mlp_weights.pt` by default); they are not produced by a
training loop.

Set an API key in the shell, then give the model an explicit task and model ID:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
uv run mnist-wsp-llm --model <model-id> "Inspect the model and try to improve its validation accuracy by directly editing its weights."
```

For an article-style from-scratch experiment, reset the active weights to zero
and start with no task text:

```powershell
uv run mnist-wsp-llm --model <model-id> --from-scratch
```

Add `--architecture mlp` to use the one-hidden-layer fully connected network
instead of the default CNN:

```powershell
uv run mnist-wsp-llm --model <model-id> --from-scratch --architecture mlp
```

This mode initializes every MNIST parameter to zero and asks the model to write
the classifier directly, without gradients or a training loop. The model can
use validation forward passes to evaluate its edits. After the model returns,
the CLI also evaluates the final weights on the official test split.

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
