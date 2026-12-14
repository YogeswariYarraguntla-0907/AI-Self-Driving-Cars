
# Credit Card Fraud Detection

## Project Overview

A Machine Learning project that identifies potentially
fraudulent credit card transactions using Logistic Regression.

## Dataset

Credit Card Fraud Detection Dataset.

Source:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains 284,807 transactions and 492 fraud cases.

The original dataset is not included in this repository.
Download it separately and use the Colab notebook to train the model.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Gradio
- Logistic Regression

## Project Workflow

1. Dataset collection
2. Data exploration
3. Class imbalance analysis
4. Feature scaling
5. Random undersampling
6. Model training
7. Cross-validation
8. Threshold tuning
9. Performance evaluation
10. Cost-sensitive evaluation
11. Gradio deployment

## Features

- Transaction CSV upload
- Fraud probability calculation
- Potential fraud identification
- Normal transaction identification
- Interactive web interface

## How to Run

Install dependencies:

pip install -r requirements.txt

Run:

python app.py

## Limitations

- Dataset features V1-V28 are anonymized PCA components.
- Model predictions are not guaranteed to identify every fraud.
- Dataset represents a limited historical period.
- Threshold and cost assumptions are illustrative.
- Predictions should not be used as the sole basis for financial decisions.

## Conclusion

This project demonstrates imbalanced classification,
fraud detection and cost-sensitive evaluation using Machine Learning.
