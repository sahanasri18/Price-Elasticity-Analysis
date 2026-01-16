import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_elastic_data(n_days=365):
    categories = ['Beverages', 'Snacks', 'Electronics', 'Clothing']
    products = {
        'Beverages': ['P001', 'P002'],
        'Snacks': ['P003', 'P004'],
        'Electronics': ['P005', 'P006'],
        'Clothing': ['P007', 'P008']
    }
    
    # Target elasticities (negative values)
    # Beverages/Snacks usually more elastic, Electronics/Clothing might vary
    true_elasticities = {
        'Beverages': -2.5,
        'Snacks': -1.8,
        'Electronics': -0.8,
        'Clothing': -1.2
    }

    base_prices = {
        'P001': 50, 'P002': 75,
        'P003': 30, 'P004': 45,
        'P005': 500, 'P006': 1200,
        'P007': 150, 'P008': 250
    }

    data = []
    start_date = datetime(2025, 1, 1)

    for cat in categories:
        for prod_id in products[cat]:
            elasticity = true_elasticities[cat]
            base_price = base_prices[prod_id]
            
            for day in range(n_days):
                date = start_date + timedelta(days=day)
                
                # Price varies slightly
                price = base_price * (1 + np.random.uniform(-0.15, 0.15))
                
                # Promotion effect (random 5% chance)
                promotion = 1 if np.random.random() < 0.05 else 0
                if promotion:
                    price *= 0.8 # 20% discount
                
                # Competitor price
                competitor_price = base_price * (1 + np.random.uniform(-0.2, 0.1))
                
                # Demand calculation: Q = A * P^e * (other factors)
                # Log(Q) = Log(A) + e*Log(P) + noise
                # Let's simplify: Sales_Quantity = Base_Q * (Price / Base_Price)^elasticity * noise
                base_q = 100 if cat in ['Beverages', 'Snacks'] else 10
                
                noise = np.random.normal(1, 0.05)
                promo_boost = 1.3 if promotion else 1.0
                comp_effect = 1.1 if price < competitor_price else 0.9
                
                quantity = base_q * (price / base_price)**elasticity * noise * promo_boost * comp_effect
                quantity = max(1, int(quantity))
                
                data.append({
                    'Product_ID': prod_id,
                    'Category': cat,
                    'Date': date.strftime('%Y-%m-%d'),
                    'Price': round(price, 2),
                    'Sales_Quantity': quantity,
                    'Promotion': promotion,
                    'Competitor_Price': round(competitor_price, 2)
                })

    df = pd.DataFrame(data)
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/sales_data.csv', index=False)
    print(f"Generated {len(df)} records in data/sales_data.csv")

if __name__ == "__main__":
    generate_elastic_data()
