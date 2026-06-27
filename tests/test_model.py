import pytest
import joblib
import pandas as pd
import os

@pytest.fixture
def sample_data():
    sample_path = 'data/processed/sample_for_dashboard.csv'
    if not os.path.exists(sample_path):
        pytest.skip("Sample data not found. Run training script first.")
    return pd.read_csv(sample_path)

def test_model_artifact_exists():
    """Ensure the LightGBM model artifact was generated and saved."""
    assert os.path.exists('models/lgbm_model.pkl')

def test_model_prediction(sample_data):
    """Ensure the model can successfully predict on unseen sample data."""
    clf = joblib.load('models/lgbm_model.pkl')
    
    if 'TARGET' in sample_data.columns:
        X = sample_data.drop(columns=['TARGET'])
    else:
        X = sample_data
        
    # Apply category mappings and force remaining objects to numeric
    category_mappings = joblib.load('models/category_mappings.pkl')
    for c in X.columns:
        if c in category_mappings:
            X[c] = X[c].astype(category_mappings[c])
        elif X[c].dtype == 'object' or X[c].dtype.name == 'string':
            X[c] = pd.to_numeric(X[c], errors='coerce')
        
    # Perform prediction
    preds = clf.predict_proba(X)
    
    # Assertions
    assert preds.shape[0] == X.shape[0], "Prediction rows do not match input rows"
    assert preds.shape[1] == 2, "Prediction should output probabilities for 2 classes"
    assert (preds >= 0).all() and (preds <= 1).all(), "Probabilities must be between 0 and 1"
