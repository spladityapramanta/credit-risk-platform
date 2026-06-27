import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import os

def main():
    print("Loading processed data...")
    df = pd.read_parquet('data/processed/processed_train_data.parquet')
    
    print("Filtering features...")
    # Drop ID column
    if 'SK_ID_CURR' in df.columns:
        df = df.drop(columns=['SK_ID_CURR'])
        
    print(f"Data shape: {df.shape}")
    
    X = df.drop(columns=['TARGET'])
    y = df['TARGET']
    
    # Identify numerical and categorical columns for the Logistic Regression baseline
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'string']).columns.tolist()
    
    # Create category mappings for LightGBM to ensure consistency
    category_mappings = {}
    for c in categorical_features:
        X[c] = X[c].astype('category')
        category_mappings[c] = X[c].dtype
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("--- Training Baseline Logistic Regression ---")
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=500, random_state=42))
    ])
    
    lr_pipeline.fit(X_train, y_train)
    lr_pred_proba = lr_pipeline.predict_proba(X_test)[:, 1]
    lr_auc = roc_auc_score(y_test, lr_pred_proba)
    print(f"Logistic Regression ROC-AUC: {lr_auc:.4f}")
    
    print("\n--- Training LightGBM Model ---")
    clf = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        class_weight='balanced',
        random_state=42,
        verbosity=-1
    )
    clf.fit(X_train, y_train)
    
    lgb_pred_proba = clf.predict_proba(X_test)[:, 1]
    lgb_auc = roc_auc_score(y_test, lgb_pred_proba)
    print(f"LightGBM ROC-AUC: {lgb_auc:.4f}")
    
    print(f"\nPerformance Gain with LightGBM over Baseline: {lgb_auc - lr_auc:.4f} AUC points")
    
    print("\nSaving LightGBM model for the dashboard...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(clf, 'models/lgbm_model.pkl')
    joblib.dump(category_mappings, 'models/category_mappings.pkl')
    
    sample_data = df.sample(100, random_state=42)
    sample_data.to_csv('data/processed/sample_for_dashboard.csv', index=False)
    
    print("Training complete!")

if __name__ == '__main__':
    main()
