# CivicPulse — 5,000-Record ML Project

## Project
CivicPulse classifies English civic complaints into:
- Category: Road, Water, Electricity, Health, Sanitation, Other
- Priority: Low, Medium, High

The ML pipeline uses TF-IDF (unigrams + bigrams) with Linear SVM. Logistic Regression and Multinomial Naive Bayes are retained for model comparison.

## Dataset files
- `data/english_complaints_dataset.csv` — expanded raw dataset (5,000 rows)
- `data/english_complaints_clean.csv` — output of the project cleaning script (4,994 rows)
- `data/english_complaints_dataset_original.csv` — preserved original raw dataset (1,551 rows)
- `data/english_complaints_clean_original.csv` — preserved original cleaned dataset (1,545 rows)

The additional complaints are synthetically generated. They should not be described as real citizen submissions.

## Run the project
Run commands from the `cp` project directory:

```bash
python scripts/clean_data.py
python scripts/prepare_data.py
python scripts/compare_models.py
python scripts/train_model.py
streamlit run app.py
```

`clean_data.py` creates the cleaned dataset and review/invalid reports. Suspicious wording is flagged for review, not automatically deleted.

## Evaluation design
The comparison and final-training scripts now use a source-aware split:
1. Split the preserved original cleaned dataset into 80% training and 20% test (random_state=42, stratified by category).
2. Add the new records only to the training portion.
3. Evaluate on the held-out original complaints only.
4. After evaluation, refit the deployment SVM models on all 4,994 cleaned records.

This prevents the newly generated template-style records from appearing in both the training and test sets.

### Current held-out-original results

| Task | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Category | SVM | 96.12% | 96.09% |
| Category | Logistic Regression | 94.82% | 94.88% |
| Category | Naive Bayes | 94.82% | 94.84% |
| Priority | SVM | 89.97% | 89.86% |
| Priority | Logistic Regression | 82.52% | 82.79% |
| Priority | Naive Bayes | 77.67% | 78.08% |

Test set size: 309 held-out original complaints. Training set size: 4,685 (1,236 original training rows + 3,449 added rows).

### Important limitations
- Both original and added datasets are synthetic; held-out evaluation is not real-world validation.
- The added complaints use repeated sentence structures. This can make random row-level train/test splits overly optimistic, which is why the project now evaluates against an original-only holdout.
- Current results do not show a meaningful improvement over the original SVM baseline on the same original holdout. The expanded data mainly increases training volume.
- The previous external test contained only 18 examples and is too small to support a strong generalization claim.
- LinearSVC decision scores are not calibrated probabilities. Do not present them as confidence percentages.

## Main output files
- `results/model_comparison_results.csv` — fair comparison of all three algorithms
- `results/final_model_evaluation.csv` — final SVM held-out evaluation
- `results/svm_test_predictions.csv` — predictions on the held-out original test set
- `results/complaints_need_review.csv` — suspicious records retained for review
- `models/category_svm_pipeline.pkl` — final category model trained on all cleaned data
- `models/priority_svm_pipeline.pkl` — final priority model trained on all cleaned data
