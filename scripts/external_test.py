
# ==========================================
# EXTERNAL TEST: FINAL SVM MODELS
# ==========================================

from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PATHS AND LOAD MODELS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

category_model = joblib.load(
    MODEL_DIR / "category_svm_pipeline.pkl"
)
priority_model = joblib.load(
    MODEL_DIR / "priority_svm_pipeline.pkl"
)

# ==========================================
# 2. INDEPENDENT COMPLAINTS
# ==========================================

external_data = [
    # Road
    {
        "complaint_text": "A section of the road has collapsed beside the bridge, leaving a deep drop where vehicles pass.",
        "category": "Road", "priority": "High"
    },
    {
        "complaint_text": "Pedestrians have to walk around construction materials blocking the footpath near the library.",
        "category": "Road", "priority": "Medium"
    },
    {
        "complaint_text": "The lane marking outside our housing society has faded and should be repainted.",
        "category": "Road", "priority": "Low"
    },

    # Water
    {
        "complaint_text": "Several households have reported a chemical smell in their drinking water, and people have already consumed it.",
        "category": "Water", "priority": "High"
    },
    {
        "complaint_text": "A leaking pipe has kept the pavement wet for days and is wasting water near the market.",
        "category": "Water", "priority": "Medium"
    },
    {
        "complaint_text": "The handle on the public drinking-water tap is loose and needs a routine repair.",
        "category": "Water", "priority": "Low"
    },

    # Electricity
    {
        "complaint_text": "A fallen cable is sparking beside the school gate, where children walk every morning.",
        "category": "Electricity", "priority": "High"
    },
    {
        "complaint_text": "Power has been unavailable across several shops since early afternoon, interrupting their work.",
        "category": "Electricity", "priority": "Medium"
    },
    {
        "complaint_text": "The light inside the public notice board shelter is not working and should be checked.",
        "category": "Electricity", "priority": "Low"
    },

    # Health
    {
        "complaint_text": "The clinic's oxygen supply equipment has stopped working while patients requiring oxygen are being treated.",
        "category": "Health", "priority": "High"
    },
    {
        "complaint_text": "People arriving for vaccination appointments are being turned away because the service desk is closed today.",
        "category": "Health", "priority": "Medium"
    },
    {
        "complaint_text": "The waiting room at the public clinic needs a replacement notice showing the updated visiting hours.",
        "category": "Health", "priority": "Low"
    },

    # Sanitation
    {
        "complaint_text": "Sewage is flowing into ground-floor homes, and families are unable to use their rooms safely.",
        "category": "Sanitation", "priority": "High"
    },
    {
        "complaint_text": "The waste collection truck has missed our street several times this week, leaving bins full.",
        "category": "Sanitation", "priority": "Medium"
    },
    {
        "complaint_text": "A few wrappers and paper cups have been left near the park entrance after the weekend.",
        "category": "Sanitation", "priority": "Low"
    },

    # Other
    {
        "complaint_text": "A large section of the public playground's climbing frame has broken and children can reach sharp edges.",
        "category": "Other", "priority": "High"
    },
    {
        "complaint_text": "Night-time construction noise from a nearby municipal project is disturbing residents' sleep.",
        "category": "Other", "priority": "Medium"
    },
    {
        "complaint_text": "The public office information board still displays last year's application dates and needs updating.",
        "category": "Other", "priority": "Low"
    }
]

external_df = pd.DataFrame(external_data)
X_external = external_df["complaint_text"]

# ==========================================
# 3. PREDICT BOTH TARGETS
# ==========================================

external_df["predicted_category"] = (
    category_model.predict(X_external)
)
external_df["predicted_priority"] = (
    priority_model.predict(X_external)
)

external_df["category_correct"] = (
    external_df["category"] ==
    external_df["predicted_category"]
)
external_df["priority_correct"] = (
    external_df["priority"] ==
    external_df["predicted_priority"]
)

# ==========================================
# 4. EVALUATE
# ==========================================

def evaluate(target, predicted, task_name):
    accuracy = accuracy_score(target, predicted)
    macro_f1 = f1_score(
        target, predicted,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 60)
    print(task_name.upper(), "EXTERNAL TEST")
    print("=" * 60)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        target,
        predicted,
        zero_division=0
    ))

    labels = sorted(target.unique())
    print("Confusion Matrix; label order:", labels)
    print(confusion_matrix(
        target,
        predicted,
        labels=labels
    ))

    return accuracy, macro_f1


cat_accuracy, cat_f1 = evaluate(
    external_df["category"],
    external_df["predicted_category"],
    "Category"
)

pri_accuracy, pri_f1 = evaluate(
    external_df["priority"],
    external_df["predicted_priority"],
    "Priority"
)

# ==========================================
# 5. SHOW INDIVIDUAL PREDICTIONS
# ==========================================

print("\n========== INDIVIDUAL PREDICTIONS ==========")
print(external_df[[
    "complaint_text",
    "category",
    "predicted_category",
    "category_correct",
    "priority",
    "predicted_priority",
    "priority_correct"
]].to_string(index=False))

print("\n========== INCORRECT PREDICTIONS ==========")
mistakes = external_df[
    (~external_df["category_correct"]) |
    (~external_df["priority_correct"])
]

if mistakes.empty:
    print("No incorrect predictions.")
else:
    print(mistakes[[
        "complaint_text",
        "category",
        "predicted_category",
        "priority",
        "predicted_priority"
    ]].to_string(index=False))

# ==========================================
# 6. SAVE RESULTS
# ==========================================

summary = pd.DataFrame([
    {
        "task": "Category",
        "model": "Final SVM",
        "accuracy": cat_accuracy,
        "macro_f1": cat_f1,
        "test_samples": len(external_df)
    },
    {
        "task": "Priority",
        "model": "Final SVM",
        "accuracy": pri_accuracy,
        "macro_f1": pri_f1,
        "test_samples": len(external_df)
    }
])

external_df.to_csv(
    RESULTS_DIR / "external_test_results.csv",
    index=False
)
summary.to_csv(
    RESULTS_DIR / "external_test_summary.csv",
    index=False
)

print("\nSaved:")
print(RESULTS_DIR / "external_test_results.csv")
print(RESULTS_DIR / "external_test_summary.csv")