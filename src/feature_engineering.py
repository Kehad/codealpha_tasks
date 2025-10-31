import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

class CreditFeatureEngineer:
    def __init__(self, config):
        self.config = config
        self.preprocessor = None
        self.feature_names = None
    
    def create_features(self, df):
        """Feature engineering"""
        df = df.copy()
        
        # 1. Debt-to-Income Ratio (if not present)
        if 'debt_to_income' not in df.columns:
            df['debt_to_income'] = df['loan_amount'] / (df['income'] + 1)
        
        # 2. Credit Utilization
        df['credit_utilization'] = df['loan_amount'] / (df['income'] * 12)
        
        # 3. Age groups
        df['age_group'] = pd.cut(df['age'], bins=[0, 30, 45, 60, 100], labels=['young', 'middle', 'senior', 'elder'])
        
        # 4. Income stability proxy
        df['income_stability'] = (df['income'] > df['income'].median()).astype(int)
        
        return df
    
    def build_preprocessor(self):
        """Build preprocessing pipeline"""
        num_features = self.config['features']['numerical'] + ['debt_to_income', 'credit_utilization']
        cat_features = self.config['features']['categorical'] + ['age_group']
        
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, num_features),
                ('cat', categorical_transformer, cat_features)
            ])
        
        return self.preprocessor
    
    def transform(self, df):
        """Apply preprocessing"""
        df_engineered = self.create_features(df)
        X = df_engineered.drop(['creditworthiness', 'credit_score'], axis=1, errors='ignore')
        y = df_engineered['creditworthiness']
        
        X_transformed = self.preprocessor.fit_transform(X)
        self.feature_names = self.preprocessor.get_feature_names_out()
        
        return X_transformed, y