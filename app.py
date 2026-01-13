import streamlit as st
import joblib
from features import query_point_creator

@st.cache_resource
def load_artifacts():
    model = joblib.load("model/xgb_quora_model.pkl")
    threshold = 0.4
    return model, threshold

model, threshold = load_artifacts()

st.title("Quora Duplicate Question Detector")

q1 = st.text_area("Question 1")
q2 = st.text_area("Question 2")

if st.button("Check Duplicate"):
    if q1.strip() and q2.strip():
        X = query_point_creator(q1, q2)

        prob = model.predict_proba(X)[0][1]

        if prob >= threshold:
            if prob >= 0.7:
                st.success(
                    "🔁 These questions are very likely duplicates.\n\n"
                    f"**Similarity confidence:** {prob:.2f}"
                )
            else:
                st.warning(
                    "⚠️ These questions appear similar and may be duplicates.\n\n"
                    f"**Similarity confidence:** {prob:.2f}"
                )
        else:
            st.info(
                "✅ These questions are likely asking different things.\n\n"
                f"**Similarity confidence:** {1 - prob:.2f}"
            )
