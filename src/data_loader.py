import pandas as pd
import yaml
from pathlib import Path

class CreditDataLoader:
    def __init__(self, config_path="config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.raw_path = Path(self.config['data']['raw_path'])
        self.processed_path = Path(self.config['data']['processed_path'])
        self.processed_path.parent.mkdir(exist_ok=True)
    
    def load_or_generate(self):
        """Load data if exists, else generate synthetic"""
        if self.raw_path.exists():
            print("Loading real dataset...")
            df = pd.read_csv(self.raw_path)
        else:
            print("Generating synthetic credit data...")
            from src.utils import generate_synthetic_credit_data
            df = generate_synthetic_credit_data()
            df.to_csv(self.raw_path, index=False)
            print(f"Synthetic data saved to {self.raw_path}")
        
        return df