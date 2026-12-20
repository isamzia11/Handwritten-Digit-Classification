#Name : Isam Zia
#Roll no : TRN-2026-000346
"""Command-line entry point for the handwritten digit classifier.

Usage:
    python main.py train         # inspect data, baseline, train, save model and curves
    python main.py evaluate      # load saved model, metrics, confusion matrix, plots
    python main.py predict       # predict one validation image with the saved model
    python main.py experiments   # learning-rate + small-model experiments, then final model
    python main.py all           # train + evaluate (no learning-rate experiments)

Options:
    --epochs N          number of training epochs (default 30)
    --output-root DIR   folder that holds models/ and outputs/ (default: project folder)
    --index N           which validation image to predict (default 0)
"""

import argparse
import os

from src.data_loader import prepare_data
from src.evaluate import compute_baseline_accuracy, evaluate_model, plot_confusion_matrix
from src.experiments import run_learning_rate_experiments, run_small_model_experiment
from src.model import DigitClassifier, count_parameters, load_model, save_model
from src.predict import predict_example
from src.train import BATCH_SIZE, EPOCHS, LEARNING_RATE, save_history, set_seed, train_model
from src.visualize import plot_loss_curves, plot_predictions, plot_sample_digits


def get_paths(output_root):
    """Build every file path used by the pipeline from one root folder."""
    models_dir = os.path.join(output_root, "models")
    outputs_dir = os.path.join(output_root, "outputs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    paths = {
        "model": os.path.join(models_dir, "digit_classifier.pth"),
        "curves": os.path.join(outputs_dir, "curves.png"),
        "history": os.path.join(outputs_dir, "training_history.csv"),
        "confusion_matrix": os.path.join(outputs_dir, "confusion_matrix.png"),
        "sample_digits": os.path.join(outputs_dir, "sample_digits.png"),
        "predictions": os.path.join(outputs_dir, "predictions.png"),
        "mistakes": os.path.join(outputs_dir, "mistakes.png"),
    }
    return paths


def run_train(epochs, paths):
    """Data inspection, baseline, training, curves and model saving."""
    X_train, X_val, y_train, y_val = prepare_data(verbose=True)

    print("=== Baseline ===")
    compute_baseline_accuracy(y_train, y_val)

    print("=== Training ===")
    print(f"Learning rate: {LEARNING_RATE}, epochs: {epochs}, batch size: {BATCH_SIZE}")
    set_seed()
    model = DigitClassifier()
    print(f"Trainable parameters: {count_parameters(model)}")
    history = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        learning_rate=LEARNING_RATE,
        epochs=epochs,
        batch_size=BATCH_SIZE,
    )
    print()

    save_model(model, paths["model"])
    save_history(history, paths["history"])
    plot_loss_curves(history, paths["curves"])
    print()
    return model


def run_evaluate(paths):
    """Load the saved model, print metrics and save evaluation plots."""
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)
    model = load_model(paths["model"])

    results = evaluate_model(model, X_val, y_val)
    plot_confusion_matrix(y_val.numpy(), results["predictions"].numpy(), paths["confusion_matrix"])
    plot_sample_digits(X_train.numpy(), y_train.numpy(), paths["sample_digits"])
    predictions = results["predictions"]
    plot_predictions(
        X_val.numpy(),
        y_val.numpy(),
        predictions.numpy(),
        paths["predictions"],
        title="Model Predictions on Validation Images",
    )

    # Only the validation images the model got wrong
    wrong = predictions != y_val
    plot_predictions(
        X_val[wrong].numpy(),
        y_val[wrong].numpy(),
        predictions[wrong].numpy(),
        paths["mistakes"],
        title="Validation Images the Model Got Wrong",
    )
    print()
    return results


def main():
    parser = argparse.ArgumentParser(description="Handwritten digit classifier (PyTorch)")
    parser.add_argument(
        "command",
        choices=["train", "evaluate", "predict", "experiments", "all"],
        help="which part of the pipeline to run",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="number of training epochs")
    parser.add_argument("--output-root", default=".", help="folder that holds models/ and outputs/")
    parser.add_argument("--index", type=int, default=0, help="validation image index for predict")
    args = parser.parse_args()

    paths = get_paths(args.output_root)

    if args.command == "train":
        run_train(args.epochs, paths)

    elif args.command == "evaluate":
        run_evaluate(paths)

    elif args.command == "predict":
        predict_example(index=args.index, model_path=paths["model"])

    elif args.command == "experiments":
        experiments_dir = os.path.join(args.output_root, "outputs", "experiments")
        run_learning_rate_experiments(epochs=args.epochs, output_dir=experiments_dir)
        run_small_model_experiment(epochs=args.epochs, output_dir=experiments_dir)
        print("=== Final model (learning rate 0.001) ===")
        run_train(args.epochs, paths)

    elif args.command == "all":
        run_train(args.epochs, paths)
        run_evaluate(paths)


if __name__ == "__main__":
    main()
