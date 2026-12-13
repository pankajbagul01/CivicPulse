
from pathlib import Path

import joblib
import streamlit as st


# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Civic Complaint Classifier",
    page_icon="🏛️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# -------------------- CATEGORY INFORMATION --------------------
CATEGORY_INFO = {
    "Road": "Potholes, damaged roads, broken pavements, and traffic-related road issues.",
    "Water": "Water shortages, leaking pipelines, contaminated water, and drainage supply issues.",
    "Electricity": "Power cuts, damaged electric poles, faulty streetlights, and wiring problems.",
    "Health": "Public health concerns, unsafe conditions, and problems involving local health services.",
    "Sanitation": "Garbage collection, overflowing bins, dirty streets, and waste disposal problems.",
    "Other": "Civic complaints that do not fit into the other available categories."
}


# -------------------- SAMPLE COMPLAINTS --------------------
SAMPLES = {
    "Road: Pothole near school":
        "A large pothole near the school is causing traffic problems.",
    "Water: No water supply":
        "There has been no water supply in our area for two days.",
    "Electricity: Streetlight":
        "The streetlight outside our building has not been working for a week.",
    "Health: Public health":
        "Stagnant water near the houses is creating an unhealthy environment.",
    "Sanitation: Garbage":
        "Garbage has been piling up near the residential building for several days.",
    "Other: Public issue":
        "The public park gate is damaged and needs attention."
}


# -------------------- LOAD MODELS --------------------
@st.cache_resource
def load_models():
    category_model = joblib.load(
        MODEL_DIR / "category_svm_pipeline.pkl"
    )
    priority_model = joblib.load(
        MODEL_DIR / "priority_svm_pipeline.pkl"
    )
    return category_model, priority_model


# -------------------- SESSION STATE --------------------
if "complaint_input" not in st.session_state:
    st.session_state.complaint_input = ""

if "sample_choice" not in st.session_state:
    st.session_state.sample_choice = "Choose a sample"


def load_sample():
    selected = st.session_state.sample_choice
    if selected in SAMPLES:
        st.session_state.complaint_input = SAMPLES[selected]


# -------------------- HEADER --------------------
st.title("🏛️ Civic Complaint Classifier")
st.write(
    "Enter an English civic complaint to predict its category "
    "and priority using Machine Learning."
)

st.divider()


# -------------------- INPUT --------------------
st.subheader("Submit a complaint")

st.selectbox(
    "Try a sample complaint",
    options=["Choose a sample"] + list(SAMPLES.keys()),
    key="sample_choice",
    on_change=load_sample
)

complaint = st.text_area(
    "Enter your complaint",
    key="complaint_input",
    height=130,
    placeholder="Example: There is a large pothole near the school..."
)

classify = st.button(
    "Classify Complaint",
    type="primary",
    use_container_width=True
)


# -------------------- PREDICTION --------------------
if classify:
    if not complaint.strip():
        st.warning("Please enter a complaint before classifying.")
    else:
        try:
            category_model, priority_model = load_models()

            category = category_model.predict([complaint])[0]
            priority = priority_model.predict([complaint])[0]

            st.divider()
            st.header("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Category")
                st.markdown(f"### 🏷️ {category}")

            with col2:
                st.subheader("Priority")

                if priority == "High":
                    st.error(f"🔴 {priority}")
                elif priority == "Medium":
                    st.warning(f"🟠 {priority}")
                else:
                    st.success(f"🟢 {priority}")

            st.success("Complaint classified successfully!")

            st.subheader("About this category")
            description = CATEGORY_INFO.get(
                category,
                "No description is available for this category."
            )
            st.info(description)

            st.subheader("What does the priority mean?")
            st.markdown(
                """
                - 🔴 **High:** Potentially urgent or serious disruption.
                - 🟠 **Medium:** Significant issue without an indicated
                  immediate danger.
                - 🟢 **Low:** Routine or minor issue.
                """
            )

            st.caption(
                "Priority labels use a synthetic project rubric. "
                "These predictions are not an official emergency "
                "assessment or a substitute for civic authority review."
            )

        except FileNotFoundError:
            st.error(
                "Model files were not found. Please check that both "
                "trained .pkl files are inside the models folder."
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")


# -------------------- FOOTER --------------------
st.divider()
st.caption(
    "College ML Project | TF-IDF + Linear SVM | "
    "Trained on synthetic English civic complaints"
)