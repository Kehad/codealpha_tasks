from src.data_preprocessing import MedicalDataPreprocessor
from src.models import DiseasePredictor
from src.evaluation import ModelEvaluator
import pandas as pd
import joblib

def main():
    # Initialize components
    preprocessor = MedicalDataPreprocessor()
    predictor = DiseasePredictor()
    evaluator = ModelEvaluator()
    
    # Load and preprocess all datasets
    datasets = preprocessor.load_datasets()
    all_results = {}
    
    for dataset_name, df in datasets.items():
        # Preprocess
        X_train, X_test, y_train, y_test = preprocessor.preprocess(df, dataset_name)
        
        # Train and evaluate models
        cv_scores = predictor.train_evaluate(X_train, X_test, y_train, y_test, dataset_name)
        all_results[dataset_name] = predictor.results
        
        # Plot results
        evaluator.plot_results(predictor.results, dataset_name)
        evaluator.print_detailed_metrics(predictor.results, dataset_name)
    
    # Summary comparison across datasets
    print_summary(all_results)
    
    # Save best models
    save_best_models(all_results)
    
    return all_results

def print_summary(all_results):
    """Print summary comparison across datasets and models"""
    print("\n" + "="*100)
    print("FINAL SUMMARY - BEST MODEL PER DATASET")
    print("="*100)
    
    summary_df = pd.DataFrame()
    for dataset_name, results in all_results.items():
        best_model = max(results.items(), key=lambda x: x[1]['test_accuracy'])
        print(f"{dataset_name.upper():15} | Best: {best_model[0].split('_')[-1]:15} | Acc: {best_model[1]['test_accuracy']:.4f}")
    
    print("\n" + "="*100)
    print("RANKING ALL MODELS ACROSS DATASETS")
    print("="*100)
    
    all_accuracies = []
    for dataset_results in all_results.values():
        for model_name, metrics in dataset_results.items():
            all_accuracies.append({
                'Dataset': model_name.split('_')[0],
                'Model': model_name.split('_')[-1],
                'Accuracy': metrics['test_accuracy']
            })
    
    summary_df = pd.DataFrame(all_accuracies)
    print(summary_df.sort_values('Accuracy', ascending=False).round(4))

def save_best_models(all_results):
    """Save best performing models"""
    for dataset_name, results in all_results.items():
        best_model_key = max(results.keys(), key=lambda k: results[k]['test_accuracy'])
        best_model = results[best_model_key]['model']
        joblib.dump(best_model, f'models/{dataset_name}_best_model.pkl')
        print(f"Saved best model for {dataset_name}: {best_model_key}")

if __name__ == "__main__":
    results = main()