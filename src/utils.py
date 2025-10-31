import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def generate_synthetic_credit_data(n_samples=10000):
    """Generate realistic synthetic credit dataset"""
    np.random.seed(42)
    
    data = {
        'income': np.random.lognormal(11, 0.5, n_samples).astype(int),
        'age': np.random.randint(22, 70, n_samples),
        'loan_amount': np.random.lognormal(10, 0.8, n_samples).astype(int),
        'credit_history_length': np.random.randint(1, 30, n_samples),
        'num_credit_cards': np.random.randint(0, 10, n_samples),
        'employment_status': np.random.choice(['employed', 'self-employed', 'unemployed'], n_samples, p=[0.7, 0.2, 0.1]),
        'education_level': np.random.choice(['high_school', 'bachelor', 'master', 'phd'], n_samples),
        'marital_status': np.random.choice(['single', 'married', 'divorced'], n_samples),
        'debt_to_income': np.random.beta(2, 5, n_samples),  # DTI ratio
        'payment_history': np.random.beta(8, 2, n_samples)  # On-time payment rate
    }
    
    df = pd.DataFrame(data)
    
    # Engineer target: credit_score (300-850)
    df['credit_score'] = (
        300 +
        200 * df['payment_history'] +
        150 * (df['credit_history_length'] / 30) +
        100 * (1 - df['debt_to_income']) +
        50 * (df['income'] / df['income'].max()) -
        50 * df['num_credit_cards'] * 0.1
    )
    
    # Add noise and clip
    df['credit_score'] = np.clip(df['credit_score'] + np.random.normal(0, 30, n_samples), 300, 850).astype(int)
    
    # Binary target: Good (1) if score >= 670 else Bad (0)
    df['creditworthiness'] = (df['credit_score'] >= 670).astype(int)
    
    return df