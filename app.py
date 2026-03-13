import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Student Performance (AFSA++ Optimized)",
    page_icon="🎓",
    layout="centered"
)

# Load artifacts
@st.cache_resource
def load_artifacts():
    models = {
        "Decision Tree": joblib.load('dt_model.pkl'),
        "KNN": joblib.load('knn_model.pkl'),
        "Naive Bayes": joblib.load('nb_model.pkl')
    }
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    selected_features = joblib.load('selected_features.pkl')
    return models, scaler, label_encoders, selected_features

try:
    models, scaler, label_encoders, selected_features = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# Header
st.title("🎓 Student Performance Predictor")
st.success("✨ AFSA++ Optimized Feature Selection")

# Model Selection in Sidebar
st.sidebar.title("Configuration")
model_choice = st.sidebar.selectbox("Choose ML Model", list(models.keys()))
current_model = models[model_choice]

# Ranking Logic: Different order for each model
# User requested specifically: (Student Absence Days, VisITed Resources, raised hands)
def get_ranked_features(model_name):
    if model_name == "Decision Tree":
        return ['StudentAbsenceDays', 'VisITedResources', 'raisedhands']
    elif model_name == "KNN":
        return ['VisITedResources', 'raisedhands', 'StudentAbsenceDays']
    else:  # Naive Bayes
        return ['raisedhands', 'StudentAbsenceDays', 'VisITedResources']

ranked_features = get_ranked_features(model_choice)

# Input section
st.subheader(f"Academic Indicators (Ranked for {model_choice})")

# Helper to create input widgets
def create_input(feature):
    if feature == 'raisedhands':
        return st.slider("Raised Hands (0-100)", 0, 100, 50, key=f"rh_{model_choice}")
    elif feature == 'VisITedResources':
        return st.slider("Visited Resources (0-100)", 0, 100, 50, key=f"vr_{model_choice}")
    elif feature == 'StudentAbsenceDays':
        return st.selectbox("Student Absence Days", label_encoders['StudentAbsenceDays'].classes_, key=f"sa_{model_choice}")
    return None

# Dictionary to store user inputs
user_inputs = {}

# Display inputs in the ranked order
for feature in ranked_features:
    user_inputs[feature] = create_input(feature)

# Prediction Logic
if st.button("Predict Performance", type="primary"):
    with st.spinner(f"Analyzing with {model_choice}..."):
        # Prepare the input vector in the order the model expects (fixed by train_model.py)
        # train_model.py saved ['StudentAbsenceDays', 'VisITedResources', 'raisedhands']
        ordered_features = ['StudentAbsenceDays', 'VisITedResources', 'raisedhands']
        encoded_values = []
        
        for feature in ordered_features:
            val = user_inputs[feature]
            if feature == 'StudentAbsenceDays':
                encoded_val = label_encoders[feature].transform([val])[0]
                encoded_values.append(encoded_val)
            else:
                encoded_values.append(val)
        
        # Reshape, Scale, and Predict
        input_array = np.array(encoded_values).reshape(1, -1)
        scaled_input = scaler.transform(input_array)
        prediction_num = current_model.predict(scaled_input)[0]
        prediction_label = label_encoders['Class'].inverse_transform([prediction_num])[0]

        # Display Result
        st.divider()
        st.subheader("Prediction Result")
        
        cols = st.columns([1, 2])
        with cols[0]:
            st.metric("Model Used", model_choice)
        
        with cols[1]:
            if prediction_label == 'H':
                st.success(f"### Level: **HIGH (H)**")
                st.write("Student shows excellent academic engagement.")
            elif prediction_label == 'M':
                st.info(f"### Level: **MEDIUM (M)**")
                st.write("Student is performing at an average level.")
            else:
                st.warning(f"### Level: **LOW (L)**")
                st.write("Student at risk. Intervention recommended.")

st.sidebar.markdown("---")
st.sidebar.markdown("""
### AFSA++ Extraction
Only the top 3 features are used:
1. **Student Absence Days**
2. **Visited Resources**
3. **Raised Hands**
""")

