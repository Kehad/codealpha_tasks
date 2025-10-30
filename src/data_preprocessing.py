import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class MedicalDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_datasets(self):
        """Load UCI datasets"""
        datasets = {}
        
        # 1. Heart Disease (Cleveland)
        heart_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
        columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                  'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
        heart_df = pd.read_csv(heart_url, names=columns)
        heart_df['target'] = (heart_df['target'] > 0).astype(int)  # Binary: 0/1
        datasets['heart'] = heart_df
        
        # 2. Diabetes (Pima Indians)
        diabetes_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        diabetes_columns = ['preg', 'glu', 'bp', 'skin', 'insulin', 'bmi', 
                           'pedigree', 'age', 'outcome']
        diabetes_df = pd.read_csv(diabetes_url, names=diabetes_columns)
        datasets['diabetes'] = diabetes_df
        
        # 3. Breast Cancer Wisconsin
        cancer_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
        cancer_columns = ['id', 'diagnosis'] + [f'feature_{i}' for i in range(30)]
        cancer_df = pd.read_csv(cancer_url, names=cancer_columns)
        cancer_df['diagnosis'] = (cancer_df['diagnosis'] == 'M').astype(int)
        cancer_df.drop('id', axis=1, inplace=True)
        datasets['breast_cancer'] = cancer_df
        
        return datasets
    
    def preprocess(self, df, dataset_name):
        """Preprocess dataset"""
        print(f"\n{'='*50}")
        print(f"Preprocessing {dataset_name.upper()}")
        print(f"{'='*50}")
        
        # Handle missing values
        df = df.replace('?', np.nan)
        df.fillna(df.median(numeric_only=True), inplace=True)
        
        # Encode categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != 'target' and col != 'diagnosis' and col != 'outcome':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[f'{dataset_name}_{col}'] = le
        
        # Prepare features and target
        target_col = 'target' if 'target' in df.columns else 'outcome' if 'outcome' in df.columns else 'diagnosis'
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Dataset shape: {X.shape}")
        print(f"Train shape: {X_train_scaled.shape}")
        print(f"Test shape: {X_test_scaled.shape}")
        print(f"Target distribution:\n{y.value_counts(normalize=True).round(3)}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test