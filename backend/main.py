from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import csv
import logging
import os
import threading
import uuid

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "english_complaints_clean.csv"
CATEGORY_MODEL_FILE = BASE_DIR / "models" / "category_svm_pipeline.pkl"
PRIORITY_MODEL_FILE = BASE_DIR / "models" / "priority_svm_pipeline.pkl"
COMPARISON_FILE = BASE_DIR / "results" / "model_comparison_results.csv"
FINAL_EVALUATION_FILE = BASE_DIR / "results" / "final_model_evaluation.csv"
PREDICTIONS_FILE = BASE_DIR / "results" / "svm_test_predictions.csv"
HISTORY_FILE = BASE_DIR / "results" / "prediction_history.csv"
HISTORY_COLUMNS = ["id", "complaint_text", "category", "priority", "department", "created_at"]
CATEGORY_LABELS = ["Road", "Water", "Electricity", "Health", "Sanitation", "Other"]
PRIORITY_LABELS = ["High", "Medium", "Low"]
logger = logging.getLogger("civicpulse")
HISTORY_LOCK = threading.Lock()

CATEGORY_INFO = {
    "Road": {"department": "Road Maintenance Department", "action": "Inspect the reported location and assess the road or footpath damage."},
    "Water": {"department": "Water Supply Department", "action": "Inspect the water supply line and verify the reported supply or quality issue."},
    "Electricity": {"department": "Electrical Maintenance Department", "action": "Inspect the electrical equipment and arrange safe maintenance if required."},
    "Health": {"department": "Public Health Department", "action": "Refer the issue to the relevant public health facility or inspection team."},
    "Sanitation": {"department": "Sanitation Department", "action": "Arrange an inspection of the affected public area and sanitation service."},
    "Other": {"department": "General Civic Administration", "action": "Review the complaint and assign it to the appropriate civic department."},
}

app = FastAPI(
    title="CivicPulse API",
    description="Civic complaint classification and priority prediction using saved TF-IDF and Linear SVM pipelines.",
    version="1.1.0",
)
origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictionRequest(BaseModel):
    complaint_text: str = Field(min_length=8, max_length=3000)

    @field_validator("complaint_text")
    @classmethod
    def validate_complaint(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 8:
            raise ValueError("Complaint must contain at least 8 non-whitespace characters.")
        if len(value.split()) < 3:
            raise ValueError("Please provide a little more detail in the complaint (at least 3 words).")
        return value


def load_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except (pd.errors.EmptyDataError, UnicodeDecodeError, pd.errors.ParserError, OSError) as exc:
        logger.warning("Could not read project CSV %s: %s", path.name, exc)
        return pd.DataFrame()


def load_models():
    missing = [path.name for path in (CATEGORY_MODEL_FILE, PRIORITY_MODEL_FILE) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing trained model artifact(s): " + ", ".join(missing))
    return joblib.load(CATEGORY_MODEL_FILE), joblib.load(PRIORITY_MODEL_FILE)


try:
    category_model, priority_model = load_models()
    MODEL_LOAD_ERROR = None
    logger.info("CivicPulse category and priority models loaded")
except Exception as exc:  # Keep health/docs available so deployment diagnostics remain accessible.
    category_model = priority_model = None
    MODEL_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
    logger.exception("CivicPulse model loading failed")


def require_models():
    if category_model is None or priority_model is None:
        raise HTTPException(status_code=503, detail="Prediction models are unavailable. Check the deployment model artifacts.")


def empty_history() -> pd.DataFrame:
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def read_history(strict: bool = False) -> pd.DataFrame:
    if not HISTORY_FILE.exists() or HISTORY_FILE.stat().st_size == 0:
        return empty_history()
    try:
        frame = pd.read_csv(HISTORY_FILE, dtype=str, keep_default_na=False)
        for column in HISTORY_COLUMNS:
            if column not in frame.columns:
                frame[column] = ""
        return frame[HISTORY_COLUMNS]
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        logger.warning("Complaint history could not be read; returning an empty view: %s", exc)
        if strict:
            raise RuntimeError("Existing complaint history is malformed; refusing to replace it.") from exc
        return empty_history()


def append_history(record: dict) -> None:
    """Process-safe within one worker; atomic replacement protects against partial writes."""
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_LOCK:
        history = read_history(strict=True)
        history = pd.concat([history, pd.DataFrame([{key: str(record.get(key, "")) for key in HISTORY_COLUMNS}])], ignore_index=True)
        temporary = HISTORY_FILE.with_name(f".{HISTORY_FILE.name}.{uuid.uuid4().hex}.tmp")
        try:
            history.to_csv(temporary, index=False, columns=HISTORY_COLUMNS, encoding="utf-8")
            os.replace(temporary, HISTORY_FILE)
        finally:
            if temporary.exists():
                temporary.unlink()


def get_top_features(pipeline, text: str, predicted_label: str, limit: int = 8):
    """Return positive TF-IDF feature contributions; these are not probabilities."""
    try:
        vectorizer = pipeline.named_steps["tfidf"]
        classifier = pipeline.named_steps["classifier"]
        vector = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        classes = list(classifier.classes_)
        if len(classes) == 2 and classifier.coef_.shape[0] == 1:
            weights = classifier.coef_[0] * (1 if predicted_label == classes[1] else -1)
        else:
            weights = classifier.coef_[classes.index(predicted_label)]
        contributions = vector.multiply(weights).toarray()[0]
        selected = []
        for index in contributions.argsort()[::-1]:
            value = float(contributions[index])
            if value <= 0:
                break
            if vector[0, index] != 0:
                selected.append({"feature": str(feature_names[index]), "contribution": round(value, 4)})
            if len(selected) >= limit:
                break
        return selected
    except Exception:
        logger.debug("Feature explanation unavailable", exc_info=True)
        return []


def records(frame: pd.DataFrame):
    if frame.empty:
        return []
    return frame.fillna("").to_dict(orient="records")


@app.get("/api/health", summary="Check API process health")
def health():
    loaded = category_model is not None and priority_model is not None
    return {"status": "ok", "models_loaded": loaded, "ready": loaded,
            "model_error": None if loaded else "Prediction models unavailable; see server logs."}


@app.get("/api/ready", summary="Check prediction readiness", responses={503: {"description": "One or more models are unavailable"}})
def readiness():
    loaded = category_model is not None and priority_model is not None
    if not loaded:
        raise HTTPException(status_code=503, detail="Prediction models are unavailable.")
    return {"status": "ready", "models_loaded": True}


@app.post("/api/predict", summary="Classify a civic complaint")
def predict(request: PredictionRequest):
    require_models()
    text = request.complaint_text
    try:
        category = str(category_model.predict([text])[0])
        priority = str(priority_model.predict([text])[0])
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. Please try again.") from exc
    routing = CATEGORY_INFO.get(category, CATEGORY_INFO["Other"])
    created_at = datetime.now(timezone.utc).isoformat()
    record = {
        "id": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f") + uuid.uuid4().hex[:6],
        "complaint_text": text, "category": category, "priority": priority,
        "department": routing["department"], "created_at": created_at,
    }
    try:
        append_history(record)
    except (OSError, RuntimeError) as exc:
        logger.exception("Could not persist complaint history")
        raise HTTPException(status_code=503, detail="Prediction completed but complaint history could not be saved.") from exc
    return {**record, "suggested_action": routing["action"], "is_in_scope": True,
            "explanation": {"top_features": get_top_features(category_model, text, category)}}


@app.get("/api/analytics/overview", summary="Summarize saved prediction history")
def analytics_overview():
    history = read_history()
    return {"total_complaints": int(len(history))}


@app.get("/api/dataset/summary", summary="Summarize the cleaned synthetic dataset")
def dataset_summary():
    df = load_csv(DATA_FILE)
    if df.empty or not {"category", "priority"}.issubset(df.columns):
        raise HTTPException(status_code=404, detail="Dataset summary is unavailable.")
    category_counts = df["category"].dropna().value_counts().rename_axis("category").reset_index(name="count")
    priority_counts = df["priority"].dropna().value_counts().rename_axis("priority").reset_index(name="count")
    return {
        "total_records": int(len(df)), "category_count": int(df["category"].nunique()),
        "priority_count": int(df["priority"].nunique()),
        "category_distribution": records(category_counts), "priority_distribution": records(priority_counts),
        "dataset_name": DATA_FILE.name, "dataset_type": "synthetic English civic complaint dataset",
    }


@app.get("/api/models/performance", summary="Read saved model evaluation metrics")
def model_performance():
    comparison = load_csv(COMPARISON_FILE)
    final = load_csv(FINAL_EVALUATION_FILE)

    def metric_for(task):
        if final.empty or not {"Task", "Accuracy", "Macro F1"}.issubset(final.columns):
            return {}
        rows = final[final["Task"].astype(str).str.lower() == task.lower()]
        if rows.empty:
            return {}
        row = rows.iloc[0]
        return {"accuracy": float(row["Accuracy"]), "macro_f1": float(row["Macro F1"]),
                "training_records": int(row["Training Records"]) if "Training Records" in row and pd.notna(row["Training Records"]) else None,
                "testing_records": int(row["Testing Records"]) if "Testing Records" in row and pd.notna(row["Testing Records"]) else None,
                "evaluation": str(row.get("Evaluation", ""))}

    comparison_rows = []
    if not comparison.empty and {"Task", "Model", "Accuracy", "Macro F1"}.issubset(comparison.columns):
        for _, row in comparison.iterrows():
            comparison_rows.append({"task": str(row["Task"]), "algorithm": str(row["Model"]),
                                    "accuracy": float(row["Accuracy"]), "macro_f1": float(row["Macro F1"])})
    return {"category": metric_for("Category"), "priority": metric_for("Priority"), "comparison": comparison_rows}


@app.get("/api/models/confusion-matrix", summary="Calculate matrices from held-out predictions")
def confusion_matrices():
    df = load_csv(PREDICTIONS_FILE)
    required = {"actual_category", "predicted_category", "actual_priority", "predicted_priority"}
    if df.empty or not required.issubset(df.columns):
        raise HTTPException(status_code=404, detail="Held-out prediction data is unavailable.")

    def matrix(actual_col, predicted_col, labels):
        valid = df[actual_col].notna() & df[predicted_col].notna()
        actual = df.loc[valid, actual_col].astype(str)
        predicted = df.loc[valid, predicted_col].astype(str)
        counts = confusion_matrix(actual, predicted, labels=labels).tolist()
        return {"labels": labels, "matrix": counts, "sample_count": int(valid.sum()),
                "actual_axis": "Actual label", "predicted_axis": "Predicted label"}

    return {"category": matrix("actual_category", "predicted_category", CATEGORY_LABELS),
            "priority": matrix("actual_priority", "predicted_priority", PRIORITY_LABELS)}


@app.get("/api/complaints", summary="List saved complaint predictions")
def complaints(limit: int = Query(default=100, ge=1, le=1000)):
    history = read_history()
    if not history.empty:
        history = history.sort_values("created_at", ascending=False, kind="stable")
    return {"items": records(history.head(limit))}


@app.get("/api/complaints/export.csv", summary="Download saved complaint predictions as CSV")
def export_complaints(category: str | None = Query(default=None), priority: str | None = Query(default=None), q: str | None = Query(default=None, max_length=3000)):
    history = read_history()
    if category:
        history = history[history["category"].str.casefold() == category.casefold()]
    if priority:
        history = history[history["priority"].str.casefold() == priority.casefold()]
    if q:
        query = q.casefold()
        text_matches = history["complaint_text"].str.casefold().str.contains(query, regex=False)
        history = history[text_matches | history["category"].str.casefold().str.contains(query, regex=False) | history["priority"].str.casefold().str.contains(query, regex=False)]
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_COLUMNS, extrasaction="ignore", quoting=csv.QUOTE_MINIMAL)
    writer.writeheader()
    for row in records(history):
        # Guard spreadsheet users from CSV formula injection while preserving CSV correctness.
        safe_row = {key: ("'" + str(value) if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value)
                    for key, value in row.items()}
        writer.writerow(safe_row)
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": 'attachment; filename="civicpulse_complaints.csv"'})


@app.get("/api/complaints/{complaint_id}", summary="Get one saved complaint prediction")
def complaint_detail(complaint_id: str):
    history = read_history()
    matches = history[history["id"] == complaint_id]
    if matches.empty:
        raise HTTPException(status_code=404, detail="Complaint not found.")
    return records(matches.iloc[[0]])[0]
