import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Credit Risk Dashboard", layout="wide", page_icon="🏦")

st.title("🏦 Credit Risk Modeling Platform")

@st.cache_resource
def load_models():
    clf = joblib.load('models/lgbm_model.pkl')
    category_mappings = joblib.load('models/category_mappings.pkl')
    return clf, category_mappings

@st.cache_data
def load_data():
    if os.path.exists('data/processed/sample_for_dashboard.csv'):
        return pd.read_csv('data/processed/sample_for_dashboard.csv')
    return pd.DataFrame()

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Model Performance", "Interactive Scorer"])
    
    # Check if models exist
    if not os.path.exists('models/lgbm_model.pkl'):
        st.warning("Models not found. Please wait for the ML training script to complete.")
        return
        
    clf, category_mappings = load_models()
    df_sample = load_data()
    
    if page == "Model Performance":
        st.header("Model Performance & Impact")
        
        st.subheader("LightGBM Feature Importance")
        # Extract feature importance
        importances = pd.DataFrame({
            'Feature': clf.feature_name_,
            'Importance': clf.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        
        st.bar_chart(importances.set_index('Feature').head(15))
            
    elif page == "Interactive Scorer":
        st.header("Interactive Credit Risk Scorer")
        
        if df_sample.empty:
            st.error("No sample data available for scoring.")
            return
            
        st.write("Select a customer from the database to predict their probability of default.")
        
        customer_index = st.number_input("Customer Index (Select a row to test)", min_value=0, max_value=len(df_sample)-1, value=0)
        
        customer_data = df_sample.iloc[[customer_index]]
        st.write("Customer Profile (Raw Data):")
        st.dataframe(customer_data)
        
        if st.button("Calculate Risk Score"):
            with st.spinner("Scoring customer..."):
                if 'TARGET' in customer_data.columns:
                    X = customer_data.drop(columns=['TARGET'])
                else:
                    X = customer_data
                
                # Apply category mappings
                for c in X.columns:
                    if c in category_mappings:
                        X[c] = X[c].astype(category_mappings[c])
                    elif X[c].dtype == 'object' or X[c].dtype.name == 'string':
                        X[c] = pd.to_numeric(X[c], errors='coerce')
                    
                prob_default = clf.predict_proba(X)[0][1]
                
                # Convert prob to a mock FICO-like score (300 to 850)
                # Lower prob default = higher score
                score = 850 - (prob_default * (850-300))
                
                col1, col2 = st.columns(2)
                col1.metric(label="Probability of Default", value=f"{prob_default:.2%}")
                
                delta_color = "normal"
                if score > 700:
                    delta_text = "Low Risk"
                elif score > 600:
                    delta_text = "Medium Risk"
                    delta_color = "off"
                else:
                    delta_text = "High Risk"
                    delta_color = "inverse"
                    
                col2.metric(label="Credit Risk Score", value=f"{score:.0f}", delta=delta_text, delta_color=delta_color)

if __name__ == "__main__":
    main()
