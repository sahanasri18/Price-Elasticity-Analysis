import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import pickle

st.set_page_config(page_title="Price Elasticity Dashboard", layout="wide")

st.title("📈 Price Elasticity Analysis System")
st.markdown("""
Analyze how price changes impact demand across different product categories.
Identify price-sensitive products and optimize your pricing strategy.
""")

# Load data
@st.cache_data
def load_data():
    if os.path.exists('data/sales_data.csv'):
        return pd.read_csv('data/sales_data.csv')
    return None

@st.cache_data
def load_results():
    if os.path.exists('models/elasticity_results.csv'):
        return pd.read_csv('models/elasticity_results.csv')
    return None

df = load_data()
results_df = load_results()

if df is None or results_df is None:
    st.error("Data or models not found. Please run the background scripts first.")
    st.info("Run `python generate_data.py` and `python train_model.py` to prepare the analysis.")
else:
    tabs = st.tabs(["Overview", "Category Analysis", "Price Simulator", "Batch Prediction"])

    with tabs[0]:
        st.header("Project Overview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", len(df))
        col2.metric("Product Categories", df['Category'].nunique())
        col3.metric("Most Elastic Category", results_df.loc[results_df['Price_Elasticity'].idxmin(), 'Category'])

        st.subheader("Elasticity Summary")
        st.dataframe(results_df, use_container_width=True)

        fig = px.bar(results_df, x='Category', y='Price_Elasticity', 
                     color='Interpretation', title="Price Elasticity by Category",
                     labels={'Price_Elasticity': 'Elasticity Coefficient'})
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.header("In-depth Category Analysis")
        selected_cat = st.selectbox("Select Category", df['Category'].unique())
        
        cat_data = df[df['Category'] == selected_cat]
        cat_result = results_df[results_df['Category'] == selected_cat].iloc[0]

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Elasticity", cat_result['Price_Elasticity'])
        with col2:
            st.metric("R-Squared (Model Fit)", cat_result['R_Squared'])

        fig_scatter = px.scatter(cat_data, x='Price', y='Sales_Quantity', 
                                 color='Promotion', trendline="ols",
                                 title=f"Price vs Demand: {selected_cat}")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with tabs[2]:
        st.header("Price Demand Simulator")
        sim_cat = st.selectbox("Select Category for Simulation", df['Category'].unique(), key='sim_cat')
        
        # Load model for prediction
        model_path = f'models/{sim_cat}_model.pkl'
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        base_cat_data = df[df['Category'] == sim_cat]
        avg_price = base_cat_data['Price'].mean()
        
        new_price = st.slider("Select New Price", 
                              float(avg_price * 0.5), 
                              float(avg_price * 1.5), 
                              float(avg_price))
        
        is_promo = st.checkbox("With Promotion?")
        comp_price = st.number_input("Competitor Price", value=float(avg_price))

        # Prediction: log(Q) = b0 + b1*log(P) + b2*Promo + b3*CompPrice
        log_p = np.log(new_price)
        pred_input = pd.DataFrame({
            'const': [1],
            'log_price': [log_p],
            'Promotion': [1 if is_promo else 0],
            'Competitor_Price': [comp_price]
        })
        
        log_q = model.predict(pred_input)[0]
        predicted_q = np.exp(log_q)
        
        st.success(f"Predicted Sales Quantity: **{int(predicted_q)}**")
        
        # Comparison with average
        avg_q = base_cat_data['Sales_Quantity'].mean()
        change = ((predicted_q - avg_q) / avg_q) * 100
        st.write(f"Change compared to average sales: **{change:.2f}%**")

    with tabs[3]:
        st.header("Batch Upload")
        uploaded_file = st.file_uploader("Upload CSV for predictions", type="csv")
        if uploaded_file:
            up_df = pd.read_csv(uploaded_file)
            st.write("Uploaded Data Preview:")
            st.dataframe(up_df.head())
            
            if st.button("Run Batch Predictions"):
                # Simplified batch prediction logic
                st.info("Batch prediction logic would iterate through rows and categories here.")
                st.warning("Ensure CSV has Category, Price, Promotion, Competitor_Price columns.")

