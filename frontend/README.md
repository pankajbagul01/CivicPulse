# CivicPulse React frontend

This is a standalone React + Vite + Tailwind frontend for the CivicPulse ML project. It is provided as source files only; it does not replace or package the existing Python/Streamlit project.

## Run

```bash
npm install
cp .env.example .env
npm run dev
```

Open the local Vite URL shown in the terminal (normally http://localhost:5173).

Set `VITE_API_BASE_URL` in `.env` if the FastAPI backend uses another address.

## Backend contract expected by this UI

The ZIP you supplied currently contains a Streamlit app and saved scikit-learn pipelines, not a FastAPI API. This frontend therefore needs the API layer before live predictions, history, or backend-driven charts will work.

- `GET /api/analytics/overview`
  - Example: `{ "total_complaints": 125 }`
- `GET /api/models/performance`
  - Example: `{ "category": { "accuracy": 0.96, "macro_f1": 0.96 }, "priority": { "accuracy": 0.89, "macro_f1": 0.89 }, "comparison": [{ "task": "Category", "algorithm": "Linear SVM", "accuracy": 0.96, "macro_f1": 0.96 }] }`
- `GET /api/dataset/summary`
  - Example: `{ "total_records": 4994, "category_count": 6, "priority_count": 3, "category_distribution": [{ "category": "Road", "count": 800 }], "priority_distribution": [{ "priority": "High", "count": 1200 }] }`
- `POST /api/predict`
  - Request: `{ "complaint_text": "There is a pothole near the school." }`
  - Example: `{ "category": "Road", "priority": "Medium", "department": "Road Maintenance Department", "suggested_action": "Inspect and repair the damaged road.", "is_in_scope": true, "explanation": { "top_features": [{ "feature": "pothole", "contribution": 0.42 }] } }`
  - Do not return a made-up confidence percentage. LinearSVC decision scores are not calibrated probabilities.
- `GET /api/complaints?limit=100`
  - Example: `{ "items": [{ "id": "abc123", "complaint_text": "A pothole is present near the school.", "category": "Road", "priority": "High", "department": "Road Maintenance Department", "created_at": "2026-11-14T10:30:00Z" }] }`

The UI handles unavailable endpoints by showing empty states rather than inventing analytics or model scores.

## Important integration note

Your uploaded project currently has:
- `app.py` (Streamlit)
- `models/category_svm_pipeline.pkl`
- `models/priority_svm_pipeline.pkl`
- training, cleaning, comparison and evaluation scripts

It does not currently include the FastAPI endpoints above. Build the API around the existing saved Joblib pipelines, then set `VITE_API_BASE_URL` to that backend.
