# Handwritten Digit Classification with PyTorch

An end-to-end deep learning project that trains a small neural network to recognize handwritten digits (0–9) from the Scikit-learn digits dataset. It covers the full machine learning lifecycle: data loading, preprocessing, a baseline, training with backpropagation, validation, learning-rate experiments, visualization, model saving and loading, prediction, automated tests and GitHub Actions CI.

## 1. Project overview

| Item | Value |
|---|---|
| Task | Multiclass image classification (10 classes) |
| Dataset | `sklearn.datasets.load_digits` (1,797 images, 8×8 pixels) |
| Model | Fully connected network 64 → 128 (ReLU) → 10 |
| Loss / optimizer | `CrossEntropyLoss` / Adam |
| Hardware | CPU only (no GPU needed) |

## 2. Problem statement

Given an 8×8 grayscale image of a handwritten digit, predict which digit (0–9) it shows. The model learns this with supervised learning: it sees images together with their correct labels and adjusts its weights to reduce its prediction error.

## 3. Dataset

- 1,797 samples, about 180 per digit (the classes are balanced)
- Each image has 8 × 8 = 64 pixels, used as 64 input features
- Pixel values are integers from 0 to 16
- Built into Scikit-learn, so nothing is downloaded or stored in this repository (see [data/README.md](data/README.md))

Preprocessing:

1. Divide pixel values by 16 so they lie between 0 and 1 (`X = X / 16.0`).
2. Convert features to `torch.float32` and labels to `torch.long`.
3. Split into 80% training (1,437 samples) and 20% validation (360 samples) with `stratify=y` and `random_state=42`.
4. Check shapes, value ranges and label ranges.

## 4. Neural network architecture

```python
nn.Sequential(
    nn.Linear(64, 128),   # 64*128 weights + 128 biases
    nn.ReLU(),
    nn.Linear(128, 10)    # 128*10 weights + 10 biases
)
```

The model has 9,610 trainable parameters. The last layer outputs 10 raw scores (logits). There is no Softmax layer because `CrossEntropyLoss` applies log-softmax internally.

```mermaid
flowchart LR
    A["load_digits()<br/>1,797 images"] --> B["Preprocessing<br/>X / 16, float32 / long"]
    B --> C["Train / Validation split<br/>80% / 20%, stratified, seed 42"]
    C --> D["Neural network<br/>64 → 128 ReLU → 10"]
    D --> E["Training<br/>Adam, lr 0.001, 30 epochs, batch 32"]
    E --> F["Evaluation<br/>loss, accuracy, confusion matrix"]
    E --> G["Saved model<br/>models/digit_classifier.pth"]
    G --> H["Prediction<br/>argmax of 10 scores"]
```

## 5. Technology stack

Python 3.11, PyTorch, Scikit-learn, NumPy, Matplotlib, Pytest, Git, GitHub Actions.

## 6. Project structure

```
.
├── .github/workflows/
│   ├── ci.yml                 # syntax check + unit tests on every push / PR
│   └── training-check.yml     # 2-epoch training smoke test on every push / PR
├── data/README.md             # explains that the dataset comes from Scikit-learn
├── models/                    # saved model weights (digit_classifier.pth)
├── outputs/                   # plots and CSV files created by the pipeline
│   └── experiments/           # learning-rate and small-model experiment results
├── src/
│   ├── data_loader.py         # load, inspect, normalize, split, validate
│   ├── model.py               # DigitClassifier, save_model, load_model
│   ├── train.py               # training loop, seeds, history CSV
│   ├── evaluate.py            # baseline, validation metrics, confusion matrix
│   ├── predict.py             # predict a single 64-feature input
│   ├── experiments.py         # learning-rate and 8-neuron experiments
│   └── visualize.py           # loss curves, digit grids, comparison chart
├── tests/                     # pytest tests for data, model and training
├── main.py                    # command-line entry point
├── answers.txt                # written assignment answers
├── pytest.ini                 # tells pytest where tests and source code are
└── requirements.txt
```

## 7. Installation

```bash
git clone https://github.com/isamzia11/Handwritten-Digit-Classification.git
```

```bash
cd Handwritten-Digit-Classification
```

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` instead.

```bash
pip install -r requirements.txt
```

**Google Colab:** upload or clone the repository, then run `!pip install -r requirements.txt` and `!python main.py all` in a cell. PyTorch, NumPy, Scikit-learn and Matplotlib are already installed in Colab.

## 8. Training

```bash
python main.py train
```

This prints the data inspection and baseline, trains for 30 epochs, saves the model to `models/digit_classifier.pth`, the per-epoch metrics to `outputs/training_history.csv` and the loss curves to `outputs/curves.png`. Use `--epochs N` for a shorter run.

To run training and evaluation together:

```bash
python main.py all
```

## 9. Evaluation

```bash
python main.py evaluate
```

Loads the saved model and prints validation loss, accuracy, the number of correct and incorrect predictions, the confusion matrix and the most commonly confused digits. It saves `confusion_matrix.png`, `sample_digits.png`, `predictions.png` and `mistakes.png` to `outputs/`.

## 10. Prediction

```bash
python main.py predict --index 0
```

Predicts one validation image with the saved model:

```
Validation sample index: 0
Actual digit: 5
Predicted digit: 5
Prediction: Correct
```

From Python, `predict_digit(features)` in `src/predict.py` accepts any normalized 64-value input and returns the predicted digit.

## 11. Learning-rate experiments

```bash
python main.py experiments
```

Trains the same model with learning rates 0.1, 0.001 and 0.00001, then the 8-neuron bonus model, then the final 0.001 model. Before every run the random seed is reset, so all runs use the same data split, the same initial weights and the same batch order; only the learning rate (or hidden size) changes.

## 12. Tests

```bash
pytest -v
```

17 fast tests check the data pipeline, the model shapes and parameter count, saving and loading, and that a short training run works and changes the weights.

## 13. GitHub Actions

- **`ci.yml` (Deep Learning Project CI):** on every push or pull request to `main`, it checks out the code, sets up Python 3.11, installs the CPU build of PyTorch and the requirements, compiles all Python files to catch syntax errors, then runs `pytest -v`.
- **`training-check.yml` (Training Smoke Test):** runs `python main.py all --epochs 2 --output-root ci_run` and `predict`, then checks that the model, loss curves and a 2-epoch metrics CSV were created. It writes into `ci_run/` so the real model and results are never overwritten. The full 30-epoch training and the experiments are run locally or in Colab, not in CI.

Both workflows run on GitHub once the code is pushed. Check the **Actions** tab of the repository for their status.

## 14. Results

All numbers below come from actual runs (`python main.py experiments`, then `python main.py evaluate`) on CPU with seed 42.

| Metric | Value |
|---|---|
| Baseline accuracy (always predict the most frequent training label) | 0.100 |
| Final validation accuracy (lr 0.001, 30 epochs) | **0.972** (350 / 360 correct) |
| Final training loss | 0.053 |
| Final validation loss | 0.098 |

**Learning-rate experiments** ([CSV](outputs/experiments/learning_rate_results.csv))

| Learning Rate | Final Train Loss | Final Validation Loss | Validation Accuracy |
|---|---|---|---|
| 0.1 | 0.2941 | 0.4584 | 0.9444 |
| 0.001 | 0.0531 | 0.0984 | **0.9722** |
| 0.00001 | 2.1725 | 2.1704 | 0.4639 |

- **0.1** learns very fast at first, but its steps are too big: the losses jump up and down from epoch to epoch and it ends worse than 0.001.
- **0.001** decreases smoothly and steadily and reaches the best result.
- **0.00001** is so slow that after 30 epochs the loss has barely moved from its starting value of about 2.3.

**Bonus: smaller network** ([CSV](outputs/experiments/small_model_results.csv))

| Hidden Neurons | Trainable Parameters | Validation Accuracy |
|---|---|---|
| 128 | 9,610 | 0.9722 |
| 8 | 610 | 0.7833 |

With only 8 hidden neurons the model has too little capacity: both its training and validation losses stay high (about 0.74), which is underfitting.

**Most common mistakes:** 8 predicted as 1 (4 times) and 1 predicted as 8 (2 times). Both digits have a strong vertical stroke, which is hard to tell apart at 8×8 resolution.

### Visualizations

| Loss curves | Confusion matrix |
|---|---|
| ![Loss curves](outputs/curves.png) | ![Confusion matrix](outputs/confusion_matrix.png) |

| Learning-rate comparison |
|---|
| ![Learning rate comparison](outputs/experiments/learning_rate_comparison.png) |

| Predictions | Mistakes |
|---|---|
| ![Predictions](outputs/predictions.png) | ![Mistakes](outputs/mistakes.png) |

## 15. Limitations

- The images are tiny (8×8) and clean; the model would not work directly on real photos or larger images such as MNIST (28×28).
- A fully connected network ignores the 2D structure of the image.
- There is only a training/validation split (as the assignment requires), so the validation accuracy is also the number we tuned on; a separate test set would give a more independent estimate.
- 360 validation images is a small sample: one more mistake changes accuracy by about 0.3 percentage points.

## 16. Future improvements

- A small convolutional neural network (CNN) that uses the 2D pixel layout
- A separate test set or k-fold cross-validation
- Early stopping based on validation loss
- Data augmentation (small shifts and rotations)
- Per-class precision and recall
