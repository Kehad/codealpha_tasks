from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class ModelEvaluator:
    @staticmethod
    def plot_results(results, dataset_name):
        """Plot comprehensive evaluation"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'{dataset_name.upper()} - Model Performance Comparison', fontsize=16, y=0.95)
        
        model_names = [k.split('_')[-1] for k in results.keys()]
        accuracies = [results[k]['test_accuracy'] for k in results.keys()]
        cv_scores = [results[k]['cv_score'] for k in results.keys()]
        
        # Accuracy comparison
        axes[0,0].bar(model_names, accuracies, alpha=0.7, color='skyblue', edgecolor='navy')
        axes[0,0].set_title('Test Accuracy')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # CV Score comparison
        axes[0,1].bar(model_names, cv_scores, alpha=0.7, color='lightgreen', edgecolor='darkgreen')
        axes[0,1].set_title('Cross-Validation Score')
        axes[0,1].set_ylabel('CV Score')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def print_detailed_metrics(results, dataset_name):
        """Print detailed classification metrics"""
        print(f"\n{'='*80}")
        print(f"DETAILED METRICS FOR {dataset_name.upper()}")
        print(f"{'='*80}")
        
        for key, result in results.items():
            if dataset_name in key:
                print(f"\n{key.split('_')[-1].upper()}:")
                print(f"Test Accuracy: {result['test_accuracy']:.4f}")
                print(f"CV Score: {result['cv_score']:.4f} ± {result['cv_std']:.4f}")