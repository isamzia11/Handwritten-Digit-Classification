# Data

This project does **not** store any dataset files in this folder.

The handwritten digits dataset is built into Scikit-learn and is loaded in code:

```python
from sklearn.datasets import load_digits
digits = load_digits()
```

- 1,797 samples
- Each sample is an 8 x 8 grayscale image (64 pixel features)
- Pixel values range from 0 to 16
- 10 classes: the digits 0 to 9

Because the data ships with Scikit-learn, there is nothing to download and nothing to commit.
