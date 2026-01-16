import pandas as pd
import numpy as np
import statsmodels.api as sm
import os
import pickle

def calculate_elasticity():
    if not os.path.exists('data/sales_data.csv'):
        print("Data not found. Please run generate_data.py first.")
        return

    df = pd.read_csv('data/sales_data.csv')
    
    # We use a log-log model to find elasticity: log(Quantity) = beta0 + beta1 * log(Price) + ...
    # beta1 is the price elasticity.
    
    results = []
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)

    categories = df['Category'].unique()
    
    for cat in categories:
        cat_df = df[df['Category'] == cat].copy()
        
        # Log transformations
        cat_df['log_price'] = np.log(cat_df['Price'])
        cat_df['log_quantity'] = np.log(cat_df['Sales_Quantity'])
        
        # Features
        X = cat_df[['log_price', 'Promotion', 'Competitor_Price']]
        X = sm.add_constant(X)
        y = cat_df['log_quantity']
        
        model = sm.OLS(y, X).fit()
        
        elasticity = model.params['log_price']
        r_squared = model.rsquared
        
        results.append({
            'Category': cat,
            'Price_Elasticity': round(elasticity, 4),
            'R_Squared': round(r_squared, 4),
            'Interpretation': 'Elastic' if abs(elasticity) > 1 else 'Inelastic'
        })
        
        # Save model
        with open(f'{models_dir}/{cat}_model.pkl', 'wb') as f:
            pickle.dump(model, f)

    results_df = pd.DataFrame(results)
    results_df.to_csv(f'{models_dir}/elasticity_results.csv', index=False)
    print("Elasticity analysis complete. Results saved to models/elasticity_results.csv")
    print(results_df)

if __name__ == "__main__":
    calculate_elasticity()
