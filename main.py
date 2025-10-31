import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_loader import CreditDataLoader
from src.feature_engineering import CreditFeatureEngineer
from src.models import CreditScorer
from src.evaluation import CreditEvaluator

def main():
    # Load config
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize
    loader = CreditDataLoader()
    engineer = CreditFeatureEngineer(config)
    scorer = CreditScorer()
    evaluator = CreditEvaluator()
    
    # Load data
    df = loader.load_or_generate()
    print(f"Dataset loaded: {df.shape}")
    print(f"Target distribution:\n{df['creditworthiness'].value_counts(normalize=True).round(3)}")
    
    # Feature engineering
    preprocessor = engineer.build_preprocessor()
    X, y = engineer.transform(df)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['model']['test_size'],
        random_state=config['model']['random_state'], stratify=y
    )
    
    # Train models
    best_model_name, best_result = scorer.train_evaluate(X_train, y_train)
    best_model = best_result['model']
    
    # Final evaluation
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    
    evaluator.plot_metrics(y_test, y_pred, y_proba, best_model_name)
    evaluator.print_detailed_report(y_test, y_pred, y_proba)
    
    # Save model and preprocessor
    joblib.dump(best_model, 'models/credit_scoring_best_model.pkl')
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    print(f"\nModel and preprocessor saved!")
    
    # Example prediction
    print("\n" + "="*60)
    print("EXAMPLE PREDICTION")
    print("="*60)
    sample = X_test[0].reshape(1, -1)
    pred = best_model.predict(sample)[0]
    proba = best_model.predict_proba(sample)[0]
    print(f"Prediction: {'Good Credit' if pred == 1 else 'Bad Credit'}")
    print(f"Probability: Good={proba[1]:.3f}, Bad={proba[0]:.3f}")

if __name__ == "__main__":
    main()