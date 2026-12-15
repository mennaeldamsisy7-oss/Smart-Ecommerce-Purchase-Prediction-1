import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from clean_data import clean_dataset
from eda import main as run_eda
from train_models import main as run_training

if __name__ == "__main__":
    print("STEP 1: Data cleaning")
    clean_dataset()
    print("\nSTEP 2: Exploratory Data Analysis")
    run_eda()
    print("\nSTEP 3: Model training and evaluation")
    run_training()
    print("\nDone. Check the data/processed and results folders.")
