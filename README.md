# Mobile Sales Year Prediction Using ANN

## Project Overview
This project uses an Artificial Neural Network (ANN) to classify the sales year (for example, 2022–2025) from mobile sales dataset features.

## Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras

## Project Structure
```text
ann-mobile-sales/
├── ann_mobile_sales.py
├── mobile_sales_dataset.csv   # Add your dataset here
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and Run
1. Install Python 3.10 or 3.11 (recommended for a compatible TensorFlow environment).
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Place `mobile_sales_dataset.csv` in this project folder.
5. Run:

   ```bash
   python ann_mobile_sales.py
   ```

## Model Details
- Input: preprocessed mobile sales features
- Hidden layers: 64 and 32 neurons with ReLU activation
- Dropout: 20%
- Output: Softmax layer for year classes
- Optimizer: Adam
- Loss: sparse categorical cross-entropy
- Training: 50 epochs, batch size 32

## Evaluation
The script prints:
- Accuracy
- Confusion matrix
- Classification report (precision, recall, F1-score, support)

## Important Note
The supplied code removes rows with missing `Channel` values, but its prediction target is `Year`. If `Year` is the intended target, consider changing:

```python
data = data.dropna(subset=["Channel"])
```

to:

```python
data = data.dropna(subset=["Year"])
```

Also check that the remaining input features contain useful information for predicting `Year`. Model accuracy depends on the dataset and feature quality.

## Dataset
The dataset is not included. Add your own `mobile_sales_dataset.csv` file before running the project. Do not upload private or sensitive data to a public repository.
