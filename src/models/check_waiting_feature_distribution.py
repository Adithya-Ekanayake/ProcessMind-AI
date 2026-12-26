
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

files = {
    "Training": "experimental_train_dataset.csv",
    "Validation": "experimental_validation_dataset.csv",
    "Testing": "experimental_test_dataset.csv",
}

features = [
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours",
]

for name, filename in files.items():

    df = pd.read_csv(
        DATA_DIR / filename,
        usecols=features
    )

    print(f"\n{'=' * 55}")
    print(name.upper())
    print("=" * 55)

    for feature in features:

        values = df[feature]

        print(f"\nFeature: {feature}")
        print("Nonzero observations:", (values > 0).sum())
        print("Zero observations:", (values == 0).sum())
        print("Maximum:", values.max())
        print("Mean:", round(values.mean(), 4))
