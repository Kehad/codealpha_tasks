from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import numpy as np

class CreditScorer:
    def __init__(self):
        self.models = {
            'Logistic_Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision_Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
            'Random_Forest': RandomForestClassifier(
                random_state=42, n_estimators=100, max_depth=12, n_jobs=-1
            )
        }
        self.results = {}
        self.best_model = None
    
    def train_evaluate(self, X, y, cv=5):
        """Train and evaluate all models"""
        print("\n" + "="*70)
        print("MODEL TRAINING & EVALUATION")
        print("="*70)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
            
            # Train on full data
            model.fit(X, y)
            
            self.results[name] = {
                'model': model,
                'cv_auc_mean': cv_scores.mean(),
                'cv_auc_std': cv_scores.std()
            }
            
            print(f"{name:20} | CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # Select best model
        self.best_model = max(self.results.items(), key=lambda x: x[1]['cv_auc_mean'])
        print(f"\nBest Model: {self.best_model[0]} (AUC: {self.best_model[1]['cv_auc_mean']:.4f})")
        
        return self.best_model