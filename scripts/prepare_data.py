# ==========================================
# SOURCE-AWARE TRAIN / TEST PREPARATION
# ==========================================

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

FULL_DATA_PATH = DATA_DIR / "english_complaints_clean.csv"
ORIGINAL_DATA_PATH = DATA_DIR / "english_complaints_clean_original.csv"

# The original dataset provides a clean, independent test population.
# New synthetic rows are added to training only.
full_df = pd.read_csv(FULL_DATA_PATH)
original_df = pd.read_csv(ORIGINAL_DATA_PATH)

required = ["complaint_text", "category", "priority"]
for path, frame in [(FULL_DATA_PATH, full_df), (ORIGINAL_DATA_PATH, original_df)]:
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

# Identify rows added after the original dataset using all three fields.
original_keys = set(
    original_df[required].astype(str).itertuples(index=False, name=None)
)
full_keys = full_df[required].astype(str).itertuples(index=False, name=None)
added_mask = [key not in original_keys for key in full_keys]
added_df = full_df.loc[added_mask].copy()

# Split ONLY the original dataset. The held-out original rows are never
# included in training, even though the new data is appended to training.
original_train, original_test = train_test_split(
    original_df,
    test_size=0.2,
    random_state=42,
    stratify=original_df["category"]
)

train_df = pd.concat([original_train, added_df], ignore_index=True)
test_df = original_test.copy()

print("========== SOURCE-AWARE DATA SPLIT ==========")
print("Full cleaned dataset:", len(full_df))
print("Original cleaned dataset:", len(original_df))
print("Newly added training records:", len(added_df))
print("Original records used for training:", len(original_train))
print("Original records held out for testing:", len(test_df))
print("Final training records:", len(train_df))
print("Final testing records:", len(test_df))

print("\nTraining category distribution:")
print(train_df["category"].value_counts().to_string())
print("\nTesting category distribution:")
print(test_df["category"].value_counts().to_string())

print("\nThe test set contains only held-out original complaints.")
