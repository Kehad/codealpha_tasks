from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
import numpy as np

class DiseasePredictor:
    def __init__(self):
        self.models = {
            'Logistic_Regression': LogisticRegression(random_state=42, max_iter=1000),
            'SVM': SVC(random_state=42, probability=True),
            'Random_Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(random_state=42, n_jobs=-1)
        }
        self.results = {}
    
    def train_evaluate(self, X_train, X_test, y_train, y_test, dataset_name):
        """Train and evaluate all models"""
        print(f"\n{'*' * 60}")
        print(f"{'TRAINING MODELS FOR ' + dataset_name.upper():^60}")
        print(f"{'*' * 60}")
        
        cv_scores = {}
        
        for name, model in self.models.items():
            # Cross-validation
            cv_score = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            cv_scores[name] = cv_score.mean()
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            self.results[f"{dataset_name}_{name}"] = {
                'cv_score': cv_score.mean(),
                'cv_std': cv_score.std(),
                'test_accuracy': model.score(X_test, y_test),
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'model': model
            }
            
            print(f"{name:20} | CV: {cv_score.mean():.3f}±{cv_score.std():.3f} | Test: {model.score(X_test, y_test):.3f}")
        
        return cv_scores