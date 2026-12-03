
import streamlit as st
import pandas as pd
import pickle

# --------------------------------
# STEP 1: Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Student Pass Fail Prediction",
    page_icon="🎓",
    layout="centered"
)

# --------------------------------
# STEP 2: Application Title
# --------------------------------

st.title("KITSW - Student Pass / Fail Prediction")

st.write(
    "Predict student examination results "
    "using Attendance, Study Hours and Practice Papers."
)

st.divider()

# --------------------------------
# STEP 3: Load Pickle Model
# --------------------------------

@st.cache_resource
def load_model():
    with open("student_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
    st.success("Machine Learning Model Loaded Successfully!")

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# --------------------------------
# STEP 4: Student Input
# --------------------------------

st.subheader("Enter Student Details")

attendance = st.number_input(
    "Attendance Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

study_hours = st.number_input(
    "Study Hours Per Day",
    min_value=0.0,
    max_value=12.0,
    value=4.0
)

practice_papers = st.number_input(
    "Number of Practice Papers",
    min_value=0,
    max_value=30,
    value=5,
    step=1
)

# --------------------------------
# STEP 5: Prediction Button
# --------------------------------

if st.button("Predict Student Result", use_container_width=True):

    new_student = pd.DataFrame([{
        "Attendance_Percentage": attendance,
        "Study_Hours_Per_Day": study_hours,
        "Practice_Papers": practice_papers
    }])

    # Predict result
    prediction = model.predict(new_student)[0]

    # Predict probability
    probability = model.predict_proba(new_student)[0][1]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("PASS - Student is Likely to Pass")
    else:
        st.error("FAIL - Student is Likely to Fail")

    st.metric(
        "Pass Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    # Display entered details
    st.subheader("Student Details")

    result_data = pd.DataFrame({
        "Feature": [
            "Attendance Percentage",
            "Study Hours Per Day",
            "Practice Papers"
        ],
        "Value": [
            f"{attendance}%",
            study_hours,
            practice_papers
        ]
    })

    st.table(result_data)

    st.caption(
        "Prediction is based on a Logistic Regression "
        "model trained using synthetic student data. "
        "It is intended for educational demonstration."
    )

# --------------------------------
# END
# --------------------------------
