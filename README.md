# Weight-Space Programming Playground

This repository explores weight-space programming on MNIST: can an LLM
understand and hand-author a neural network by inspecting and editing its
weights? Directly writing weights has been much harder than training
the same small models with backpropagation. Hand-written models scored
very poorly in comparison to traditional backwards propogation methods.


The experiments did find a middle ground: after training a CNN,
the LLM made surgical weight edits using validation results and failing
examples from the training subset. Validation improved from 98.10% to 98.32%
(190 to 168 errors), followed by a 98.49% final score on the untouched test
set. The project is inspired by the
[weight-space programming article](https://rikiyat.github.io/blog/weight-space-programming/),
which introduces the idea of programming through neural-network weights.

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

## Experiments: hand-written weights and surgical tuning

The hand-written runs started with zero weights and used direct weight
edits; the backpropagation baselines used five training epochs. The repository's
CNN has a configurable `fc1` projection after the convolutional layers: the
hand-written run used 4 features, while the trained CNN below uses 128.

| Experiment | Setup | Result |
| --- | --- | --- |
| 1 | Hand-written linear classifier, `784 -> 10` | 67.82% validation |
| 2 | Hand-written CNN, 4/8 convolution channels, `fc1=4` | 55.41% validation; 56.17% test |
| 2 backprop | CNN, `fc1=128`, five epochs | 98.10% validation before surgical tuning |
| 3 | Hand-written MLP, `784 -> 4 -> 10` | 47.48% test |
| 3 backprop | MLP, `784 -> 4 -> 10`, five epochs | About 96% |
| 4 | Backprop CNN followed by 20 rounds of surgical weight edits | Validation: 98.10% -> 98.32%; final test: 98.49% |

The Experiment 4 error reduction was measured on validation: 190 errors became
168 on the same 10,000 examples (22 fewer, an 11.6% reduction). The final
official test evaluation was a separate result: 9,849/10,000 correct (98.49%).
The failing-example tool searches only the training subset; it does not reveal
validation or test images. The LLM uses validation scores to judge edits, and
the CLI reports the test score after the run. The test score was not used to
choose individual edits.

The experiments support a few tentative observations:

1. The Neural Network is just as much a black-box in terms of explainability and programmability
   to the LLM as it is for us. Just with a higher attention to detail.
2. The simpler neural network is the best case scenario for getting it to perform from scratch.
   Backpropagation far outperforms in 
3. Surgical edits to a trained CNN improved validation results and were
   followed by a performance increase.

### Experiment output images

| Experiment 1: hand-written linear | Experiment 2: hand-written CNN |
| --- | --- |
| ![Experiment 1 console output](assets/Experiment_1.png) | ![Experiment 2 console output](assets/Experiment_2.png) |

| Experiment 3: hand-written MLP | Experiment 4: trained CNN with surgical edits |
| --- | --- |
| ![Experiment 3 console output](assets/Experiment_3.png) | ![Experiment 4 console output](assets/Experiment_4.png) |

### Recreate the runs

Run these commands from the repository root. Set an API key and choose a model
ID available to your OpenAI account:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$model = "gpt-6.2-astra"
```

For the hand-written CNN and four-feature MLP baselines:

```powershell
uv run mnist-wsp-llm --model $model --from-scratch `
  --max-tool-rounds 20
uv run mnist-wsp-llm --model $model --from-scratch --architecture mlp `
  --fc1-features 4 --max-tool-rounds 20
```

For Experiment 4, train the CNN then point the LLM runner at
that checkpoint. The LLM runner keeps editing the same file, uses validation
scores during the run, and evaluates on the official test split when finished:

```powershell
uv run mnist-wsp-train --architecture cnn --fc1-features 128 --epochs 5 `
  --seed 42 --weights-file artifacts/mnist_cnn_trained_weights.pt
uv run mnist-wsp-llm --model $model --architecture cnn --fc1-features 128 `
  --max-tool-rounds 20 --weights-file artifacts/mnist_cnn_trained_weights.pt `
  "Inspect the trained model and improve its weights"
```

To repeat the same backpropagation-plus-surgery workflow for the four-feature
hidden-layer model:

```powershell
uv run mnist-wsp-train --architecture mlp --fc1-features 4 --epochs 5 `
  --seed 42 --weights-file artifacts/mnist_mlp_trained_weights.pt
uv run mnist-wsp-llm --model $model --architecture mlp --fc1-features 4 `
  --max-tool-rounds 20 --weights-file artifacts/mnist_mlp_trained_weights.pt `
  "Inspect the trained model and improve its weights"
```

The pure linear `784 -> 10` model in Experiment 1 is not currently a selectable
architecture in the packaged CLIs; its output is included here as an experiment
record.
