"""Learning-rate experiments and the smaller (8-neuron) model experiment.

Each run uses the same data split, batch size and number of epochs. The seed is
reset right before the model is created, so every run starts from identical
initial weights and sees the batches in the same order. The only thing that
changes is the learning rate (or the hidden layer size in the bonus).
"""

import csv
import os

from src.data_loader import prepare_data
from src.model import DigitClassifier, count_parameters
from src.train import BATCH_SIZE, EPOCHS, LEARNING_RATE, set_seed, train_model
from src.visualize import plot_learning_rate_comparison

LEARNING_RATES = [
    0.1,
    0.001,
    0.00001
]

SMALL_HIDDEN_SIZE = 8
EXPERIMENTS_DIR = os.path.join("outputs", "experiments")


def run_single_experiment(X_train, X_val, y_train, y_val, learning_rate, hidden_size, epochs):
    """Train one fresh model and return (history, number of parameters)."""
    # Same seed before creating the model -> same initial weights every run
    set_seed()
    model = DigitClassifier(hidden_size=hidden_size)
    num_parameters = count_parameters(model)

    history = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        verbose=False,
    )
    return history, num_parameters


def save_results_csv(rows, path):
    """Write a list of dictionaries (all with the same keys) to a CSV file."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Results saved to {path}")


def run_learning_rate_experiments(epochs=EPOCHS, output_dir=EXPERIMENTS_DIR):
    """Train the same model with each learning rate and save the comparison."""
    os.makedirs(output_dir, exist_ok=True)
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)

    results = []
    histories = {}

    print("=== Learning rate experiments ===")
    print(f"Epochs: {epochs}, batch size: {BATCH_SIZE}, hidden size: 128, optimizer: Adam")
    for learning_rate in LEARNING_RATES:
        print(f"Training with learning rate {learning_rate} ...")
        history, num_parameters = run_single_experiment(
            X_train, X_val, y_train, y_val, learning_rate, 128, epochs
        )
        histories[learning_rate] = history
        results.append({
            "learning_rate": learning_rate,
            "final_train_loss": round(history["train_loss"][-1], 4),
            "final_val_loss": round(history["val_loss"][-1], 4),
            "val_accuracy": round(history["val_accuracy"][-1], 4),
        })

    print()
    print("| Learning Rate | Final Train Loss | Final Validation Loss | Validation Accuracy |")
    print("|---|---|---|---|")
    for row in results:
        print(
            f"| {row['learning_rate']} | {row['final_train_loss']:.4f} | "
            f"{row['final_val_loss']:.4f} | {row['val_accuracy']:.4f} |"
        )
    print()

    save_results_csv(results, os.path.join(output_dir, "learning_rate_results.csv"))
    plot_learning_rate_comparison(histories, os.path.join(output_dir, "learning_rate_comparison.png"))
    print()
    return results


def run_small_model_experiment(epochs=EPOCHS, output_dir=EXPERIMENTS_DIR):
    """Bonus: compare the 128-neuron model with an 8-neuron model.

    Results go to their own CSV file; the main model file is never touched.
    """
    os.makedirs(output_dir, exist_ok=True)
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)

    print("=== Bonus: smaller model experiment ===")
    results = []
    for hidden_size in [128, SMALL_HIDDEN_SIZE]:
        print(f"Training model with {hidden_size} hidden neurons ...")
        history, num_parameters = run_single_experiment(
            X_train, X_val, y_train, y_val, LEARNING_RATE, hidden_size, epochs
        )
        results.append({
            "hidden_neurons": hidden_size,
            "trainable_parameters": num_parameters,
            "final_train_loss": round(history["train_loss"][-1], 4),
            "final_val_loss": round(history["val_loss"][-1], 4),
            "val_accuracy": round(history["val_accuracy"][-1], 4),
        })

    print()
    print("| Hidden Neurons | Parameters | Final Train Loss | Final Validation Loss | Validation Accuracy |")
    print("|---|---|---|---|---|")
    for row in results:
        print(
            f"| {row['hidden_neurons']} | {row['trainable_parameters']} | "
            f"{row['final_train_loss']:.4f} | {row['final_val_loss']:.4f} | {row['val_accuracy']:.4f} |"
        )
    print()

    save_results_csv(results, os.path.join(output_dir, "small_model_results.csv"))
    print()
    return results
