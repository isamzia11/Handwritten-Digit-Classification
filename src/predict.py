"""Predict the digit for a single 64-feature input using the saved model."""

import torch

from src.data_loader import prepare_data
from src.model import load_model

DEFAULT_MODEL_PATH = "models/digit_classifier.pth"


def predict_digit(features, model_path=DEFAULT_MODEL_PATH):
    """Return the predicted digit (0-9) for one normalized 64-value input."""
    # 1. Load the saved model (load_model also switches it to evaluation mode)
    model = load_model(model_path)

    # 2. Evaluation mode
    model.eval()

    # Shape (64,) becomes (1, 64): the model expects a batch of samples
    x = torch.as_tensor(features, dtype=torch.float32).reshape(1, 64)

    # 3. No gradients are needed for prediction
    with torch.no_grad():
        # 4. Forward pass gives 10 scores, one per digit
        logits = model(x)

    # 5. The digit with the highest score is the prediction
    predicted_digit = logits.argmax(dim=1).item()
    return predicted_digit


def predict_example(index=0, model_path=DEFAULT_MODEL_PATH):
    """Predict one image from the validation set and print the result."""
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)

    features = X_val[index]
    actual_digit = y_val[index].item()
    predicted_digit = predict_digit(features, model_path)

    if predicted_digit == actual_digit:
        result = "Correct"
    else:
        result = "Wrong"

    print(f"Validation sample index: {index}")
    print(f"Actual digit: {actual_digit}")
    print(f"Predicted digit: {predicted_digit}")
    print(f"Prediction: {result}")
    return actual_digit, predicted_digit
