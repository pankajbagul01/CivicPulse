# CivicPulse

CivicPulse is an academic civic complaint classification and priority prediction project. Its React dashboard submits English complaint text to a FastAPI service, where saved TF-IDF + LinearSVC pipelines predict a civic category and priority. The app also exposes dataset summaries, evaluation metrics, held-out confusion matrices, and CSV-backed prediction history.

> **Scope:** the original and expanded complaint datasets are synthetic. Evaluation scores do not establish performance on real municipal submissions. Predictions are decision support and require human review.

## Problem and objectives

Civic teams receive reports across different service areas. CivicPulse explores how text classification can help organize reports into Road, Water, Electricity, Health, Sanitation, or Other and estimate High, Medium, or Low priority. It is a portfolio and learning project, not a government service or live dispatch system.

## Features

- React 18 dashboard with overview, complaint analysis, model evaluation, confusion matrices, dataset analytics, complaint history, and project methodology.
- FastAPI endpoints for health/readiness, prediction, dataset and model analytics, history lookup, and CSV export.
- Saved category and priority TF-IDF + LinearSVC pipelines; they are loaded once when the API starts.
- Class-specific TF-IDF feature contributions for explanations. These are not probabilities.
- Process-locked, atomically replaced CSV prediction history for single-process local use.
- Search, category/priority filters, chronological sorting, detail view, and filtered CSV export.

## Screenshots

Add current screenshots here after running the application. No screenshots are included yet.

## Technology

| Area | Tools |
| --- | --- |
| Frontend | React 18, Vite, JavaScript, CSS, Recharts, Lucide React |
| Backend | Python, FastAPI, Uvicorn, Pandas, Pydantic |
| Machine learning | scikit-learn, TF-IDF, LinearSVC, Joblib |
| Storage | CSV files |

## Architecture

```mermaid
flowchart LR
  Browser[React + Vite dashboard] -->|JSON /api/predict| API[FastAPI]
  API --> Prep[Saved TF-IDF preprocessing]
  Prep --> Cat[Category LinearSVC]
  Prep --> Pri[Priority LinearSVC]
  Cat --> Route[Department routing + suggested action]
  Pri --> Route
  Route --> Hist[(CSV prediction history)]
  API -->|JSON| Browser
  Browser -->|Analytics requests| API

  Dataset[(Cleaned synthetic dataset CSV)] --> Training[Model training and comparison scripts]
  Training --> Artifacts[(Saved deployment pipelines)]
  Training --> Eval[(Evaluation CSVs + held-out predictions)]
  Artifacts --> API
  Eval --> API
```

## Repository layout

```text
backend/main.py                   FastAPI application
backend/tests/                    API and storage tests
frontend/src/                     React application and styles
data/                             Original and expanded cleaned CSV datasets
models/                           Saved category and priority pipelines
results/                          Evaluation artifacts and local history
scripts/                          Data preparation, training, and analysis scripts
app.py                            Preserved Streamlit interface
```

## Dataset and machine learning

The cleaned expanded dataset has 4,994 rows and the columns `complaint_text`, `category`, and `priority`. The evaluation script holds out 309 original complaints and combines the remaining original training examples with generated training examples. Final deployment pipelines are then fit on all 4,994 cleaned rows. The saved pipelines were serialized with scikit-learn 1.8.0, so the backend requirements pin that version for artifact compatibility. See `scripts/train_model.py` and the CSV files under `results/` for the reproducible workflow and saved metrics.

Current saved evaluation files report the following (values are read by the API from CSV at runtime):

| Task | Model | Accuracy | Macro F1 | Held-out samples |
| --- | --- | ---: | ---: | ---: |
| Category | SVM | 96.12% | 96.09% | 309 |
| Priority | SVM | 89.97% | 89.86% | 309 |

The comparison CSV also includes Logistic Regression and Multinomial Naive Bayes. The original and generated records are synthetic, so high scores on this split should not be treated as real-world validation. The saved confusion matrices are calculated from `results/svm_test_predictions.csv`, not from deployment predictions over training data.

## API

Start the API at `http://localhost:8000`. OpenAPI documentation is available at [`/docs`](http://localhost:8000/docs).

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Process and model load status |
| GET | `/api/ready` | Readiness; returns 503 if models are unavailable |
| POST | `/api/predict` | Predict category and priority; body: `{"complaint_text":"There is a large pothole near the school."}` |
| GET | `/api/analytics/overview` | Saved application prediction count |
| GET | `/api/dataset/summary` | Dataset totals and label counts |
| GET | `/api/models/performance` | Saved evaluation and algorithm comparison metrics |
| GET | `/api/models/confusion-matrix` | Held-out category and priority confusion matrices |
| GET | `/api/complaints` | Up to 1,000 recent saved predictions |
| GET | `/api/complaints/{complaint_id}` | One saved prediction |
| GET | `/api/complaints/export.csv` | Download history; optional `category` and `priority` filters |

Prediction text must have at least 8 characters, at least 3 words, and no more than 3,000 characters.

## Run locally (Windows PowerShell)

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements-dev.txt
uvicorn backend.main:app --reload
```

In a second PowerShell window:

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local
npm run dev
```

The frontend is at `http://localhost:5173`; the API is at `http://localhost:8000`. The default API base is `http://localhost:8000/api`. Set `VITE_API_BASE_URL` in `frontend/.env.local` to override it.

To run the legacy Streamlit interface, install root requirements and run `streamlit run app.py`.

## Tests and build

```powershell
python -m pytest backend/tests -v
cd frontend
npm run build
```

Tests redirect history writes to temporary files; they do not edit the real history CSV or model files.

## Deployment

Deploy both services from the Render Blueprint:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/pankajbagul01/CivicPulse)

The Blueprint builds the React frontend and FastAPI backend together. After Render finishes provisioning, visit [https://civicpulse-frontend.onrender.com](https://civicpulse-frontend.onrender.com); the API is at `https://civicpulse-api.onrender.com` and Swagger is available at `/docs`. The frontend API URL and backend CORS origin are configured in `render.yaml`. If Render assigns different service URLs, update `VITE_API_BASE_URL` and `CORS_ORIGINS` to match, then redeploy both services.

The Render free service filesystem may be ephemeral. The CSV history file is therefore suitable for local/single-process demos but is not durable production storage. For persistent, multi-worker history, attach persistent storage where supported or migrate the history layer to a managed database before relying on it. The current process lock does not coordinate multiple worker processes or multiple service instances. The first deployment must be started using the Blueprint button above; this session cannot authorize Render or verify the resulting live site.

## Limitations and future work

- Synthetic, English-only dataset; generated examples may not represent real civic language, regional dialects, or municipal workflows.
- No live government routing, authentication, or user accounts.
- CSV history is single-worker and local-disk oriented.
- Priority labels reflect the synthetic dataset rubric and are not emergency assessments.
- Future work could evaluate consented real-world data, fairness across language varieties, human review workflows, and durable multi-user storage.

## License

No license is included. The repository owner should choose a license after confirming rights for the project code and included datasets; no ownership or reuse terms are implied here.
