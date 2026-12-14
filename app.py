
import gradio as gr
import pandas as pd
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

bundle = joblib.load(
    os.path.join(BASE_DIR, 'fraud_detection_model.joblib')
)

model = bundle['model']
scaler = bundle['scaler']
features = bundle['features']
threshold = bundle['threshold']


def predict_fraud(file):

    if file is None:
        return pd.DataFrame({'Error': ['Upload a CSV file']})

    data = pd.read_csv(file)

    missing = [
        col for col in features
        if col not in data.columns
    ]

    if missing:
        return pd.DataFrame({
            'Error': ['Missing columns: ' + ', '.join(missing)]
        })

    X = data[features].apply(
        pd.to_numeric,
        errors='coerce'
    )

    if X.isnull().any().any():
        return pd.DataFrame({
            'Error': ['Invalid or missing values detected']
        })

    X_scaled = scaler.transform(X)

    probabilities = model.predict_proba(X_scaled)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    result = data.copy()

    result['Fraud Probability (%)'] = (
        probabilities * 100
    ).round(2)

    result['Prediction'] = np.where(
        predictions == 1,
        'Potential Fraud',
        'Normal Transaction'
    )

    return result


demo = gr.Interface(
    fn=predict_fraud,
    inputs=gr.File(
        label='Upload Transaction CSV',
        file_types=['.csv'],
        type='filepath'
    ),
    outputs=gr.Dataframe(label='Fraud Detection Results'),
    title='Credit Card Fraud Detection',
    description='ML-based transaction fraud detection system.'
)

if __name__ == '__main__':
    demo.launch()
