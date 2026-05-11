
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="AI Fraud Claims Investigator",
    layout="wide"
)

# Load models and files
fraud_model = joblib.load("fraud_xgboost_model.pkl")
feature_columns = joblib.load("model_feature_columns.pkl")
config = joblib.load("final_model_config.pkl")
damage_model = load_model("damage_severity_model_clean.keras")
damage_class_names = joblib.load("damage_class_names.pkl")

threshold = config["threshold"]

# Helper functions
def predict_damage_severity(uploaded_image):
    img = Image.open(uploaded_image).convert("RGB")
    img_resized = img.resize((224, 224))

    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array.astype(np.float32))

    probs = damage_model.predict(img_array)[0]
    pred_index = int(np.argmax(probs))

    return {
        "image": img,
        "predicted_class": damage_class_names[pred_index],
        "confidence": float(probs[pred_index]),
        "all_probabilities": dict(zip(damage_class_names, probs))
    }

def compare_claim_and_image(claimed_severity, predicted_image_severity, confidence):
    severity_map = {
        "Trivial Damage": 1,
        "Minor Damage": 1,
        "Moderate Damage": 2,
        "Major Damage": 3,
        "Total Loss": 3,
        "01-minor": 1,
        "02-moderate": 2,
        "03-severe": 3
    }

    claim_score = severity_map.get(claimed_severity, 0)
    image_score = severity_map.get(predicted_image_severity, 0)
    difference = abs(claim_score - image_score)

    if difference >= 2:
        status = "High inconsistency"
        recommendation = "Request additional documentation and manual review."
    elif difference == 1:
        status = "Moderate inconsistency"
        recommendation = "Review repair estimate and supporting evidence."
    else:
        status = "Consistent"
        recommendation = "Image severity generally matches the claim."

    return status, recommendation

def clean_damage_label(label):
    return label.replace("01-", "").replace("02-", "").replace("03-", "").title()

# Title
st.title("AI Fraud Claims Investigator")
st.write("A multimodal AI decision-support platform for auto insurance fraud investigation.")

tabs = st.tabs([
    "Overview",
    "Fraud + Image Scoring",
    "Model Performance",
    "Responsible AI"
])

with tabs[0]:
    st.header("Business Problem")
    st.write("""
    Auto insurance companies lose money from fraudulent claims, exaggerated repair costs,
    suspicious injury reports, and inconsistent claim evidence. Manual investigation is slow,
    inconsistent, and expensive.
    """)

    st.header("AI Solution")
    st.write("""
    This platform combines two AI components:
    1. A structured claims fraud model that predicts fraud risk from claim data.
    2. A computer vision model that predicts vehicle damage severity from uploaded accident images.
    """)

    st.header("Why This Matters")
    st.write("""
    The goal is not automatic claim denial. The goal is to help investigators prioritize claims,
    detect inconsistencies earlier, request the right documents, and speed up legitimate claims.
    """)

with tabs[1]:
    st.header("Fraud Risk + Damage Severity Scoring")

    st.subheader("Structured Claim Inputs")

    col1, col2, col3 = st.columns(3)

    with col1:
        months_as_customer = st.number_input("Months as Customer", min_value=0, value=100)
        age = st.number_input("Customer Age", min_value=18, value=40)
        policy_deductable = st.number_input("Policy Deductible", min_value=0, value=1000)
        policy_annual_premium = st.number_input("Annual Premium", min_value=0.0, value=1200.0)

    with col2:
        incident_severity = st.selectbox(
            "Claimed Incident Severity",
            ["Minor Damage", "Major Damage", "Total Loss", "Trivial Damage"]
        )
        collision_type = st.selectbox(
            "Collision Type",
            ["Rear Collision", "Side Collision", "Front Collision", "?"]
        )
        authorities_contacted = st.selectbox(
            "Authorities Contacted",
            ["Police", "Fire", "Ambulance", "Other", "None"]
        )
        police_report_available = st.selectbox(
            "Police Report Available",
            ["YES", "NO", "?"]
        )

    with col3:
        witnesses = st.number_input("Witnesses", min_value=0, value=1)
        bodily_injuries = st.number_input("Bodily Injuries", min_value=0, value=0)
        property_damage = st.selectbox("Property Damage", ["YES", "NO", "?"])
        umbrella_limit = st.number_input("Umbrella Limit", min_value=0, value=0)

    st.subheader("Claim Amounts")

    col4, col5, col6, col7 = st.columns(4)

    with col4:
        total_claim_amount = st.number_input("Total Claim Amount", min_value=0, value=50000)
    with col5:
        injury_claim = st.number_input("Injury Claim", min_value=0, value=5000)
    with col6:
        property_claim = st.number_input("Property Claim", min_value=0, value=10000)
    with col7:
        vehicle_claim = st.number_input("Vehicle Claim", min_value=0, value=35000)

    st.subheader("Upload Accident Image")
    uploaded_image = st.file_uploader(
        "Upload vehicle damage image",
        type=["jpg", "jpeg", "png"]
    )

    if st.button("Run Multimodal Investigation"):
        input_data = {col: 0 for col in feature_columns}

        input_data["months_as_customer"] = months_as_customer
        input_data["age"] = age
        input_data["policy_deductable"] = policy_deductable
        input_data["policy_annual_premium"] = policy_annual_premium
        input_data["umbrella_limit"] = umbrella_limit
        input_data["witnesses"] = witnesses
        input_data["bodily_injuries"] = bodily_injuries
        input_data["total_claim_amount"] = total_claim_amount
        input_data["injury_claim"] = injury_claim
        input_data["property_claim"] = property_claim
        input_data["vehicle_claim"] = vehicle_claim

        input_data["injury_claim_ratio"] = injury_claim / (total_claim_amount + 1)
        input_data["property_claim_ratio"] = property_claim / (total_claim_amount + 1)
        input_data["vehicle_claim_ratio"] = vehicle_claim / (total_claim_amount + 1)

        input_data["incident_severity"] = incident_severity
        input_data["collision_type"] = collision_type
        input_data["authorities_contacted"] = authorities_contacted
        input_data["property_damage"] = property_damage
        input_data["police_report_available"] = police_report_available

        input_df = pd.DataFrame([input_data])

        fraud_probability = fraud_model.predict_proba(input_df)[0][1]

        if fraud_probability >= 0.70:
            risk_level = "High"
        elif fraud_probability >= 0.40:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        decision = "Flagged for Review" if fraud_probability >= threshold else "Lower Risk"

        st.subheader("Structured Fraud Model Output")

        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud Risk Score", f"{fraud_probability:.1%}")
        m2.metric("Risk Level", risk_level)
        m3.metric("Decision", decision)

        damage_status = "No image uploaded"
        damage_recommendation = "No image evidence available."

        if uploaded_image is not None:
            damage_result = predict_damage_severity(uploaded_image)

            st.subheader("Computer Vision Damage Review")
            st.image(damage_result["image"], caption="Uploaded accident image", use_container_width=True)

            predicted_damage = damage_result["predicted_class"]
            confidence = damage_result["confidence"]

            st.metric("Image-Predicted Damage Severity", clean_damage_label(predicted_damage))
            st.metric("Image Model Confidence", f"{confidence:.1%}")

            damage_status, damage_recommendation = compare_claim_and_image(
                incident_severity,
                predicted_damage,
                confidence
            )

            st.subheader("Claim vs Image Consistency")
            st.write("Claimed Severity:", incident_severity)
            st.write("Image-Predicted Severity:", clean_damage_label(predicted_damage))
            st.write("Consistency Status:", damage_status)
            st.write("Recommendation:", damage_recommendation)

        st.subheader("Combined Investigator Summary")

        if uploaded_image is not None:
            image_summary_text = f"""
            Image Damage Review:
            - Claimed Severity: {incident_severity}
            - Image-Predicted Severity: {clean_damage_label(predicted_damage)}
            - Image Confidence: {confidence:.1%}
            - Consistency Status: {damage_status}
            """
        else:
            image_summary_text = """
            Image Damage Review:
            - No accident image was uploaded.
            - Damage severity could not be visually verified.
            """

        st.write(f"""
        Structured Fraud Risk Score: {fraud_probability:.1%}

        Structured Risk Level: {risk_level}

        Structured Decision: {decision}

        {image_summary_text}

        Recommended Action:
        {damage_recommendation}

        Investigation Guidance:
        - Review the claim amount against reported and image-based damage severity.
        - Request repair estimate, police report, and additional vehicle photos if needed.
        - Escalate to human investigation if fraud score is high or image evidence conflicts with the claim.

        Responsible AI Note:
        This system supports investigation prioritization only. It should not automatically deny claims.
        """)

with tabs[2]:
    st.header("Model Performance Dashboard")

    st.subheader("Structured Fraud Model")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{config['test_accuracy']:.0%}")
    col2.metric("Fraud Recall", f"{config['fraud_recall']:.0%}")
    col3.metric("Fraud Precision", f"{config['fraud_precision']:.0%}")
    col4.metric("ROC-AUC", f"{config['roc_auc']:.3f}")

    performance_df = pd.DataFrame([{
        "Model": config["model_name"],
        "Threshold": config["threshold"],
        "Accuracy": config["test_accuracy"],
        "Fraud Precision": config["fraud_precision"],
        "Fraud Recall": config["fraud_recall"],
        "Fraud F1": config["fraud_f1"],
        "ROC-AUC": config["roc_auc"],
        "False Positives": config["false_positives"],
        "False Negatives": config["false_negatives"]
    }])

    st.dataframe(performance_df, use_container_width=True)

    st.subheader("Computer Vision Damage Model")
    st.write("""
    The damage severity model uses transfer learning with MobileNetV2.
    It classifies uploaded vehicle damage images into minor, moderate, or severe damage.
    """)

    st.metric("Best Validation Accuracy", "70.97%")

    st.write("""
    The image model is used as supporting evidence, not as a final claim decision tool.
    Its purpose is to detect possible mismatches between reported claim severity and visible damage.
    """)

with tabs[3]:
    st.header("Responsible AI")

    st.subheader("Human Review Required")
    st.write("""
    This system should support investigators, not replace them. High-risk claims,
    high-value claims, injury-related claims, legally sensitive claims, and image mismatch cases
    should be reviewed by human investigators.
    """)

    st.subheader("False Positive Risk")
    st.write("""
    A legitimate customer may be wrongly flagged, causing claim delay, customer frustration,
    and trust loss.
    """)

    st.subheader("False Negative Risk")
    st.write("""
    A fraudulent claim may be missed, causing direct financial loss and higher future premiums.
    """)

    st.subheader("Fairness and Privacy")
    st.write("""
    Sensitive personal identifiers should not be used for unfair decision-making.
    Geographic, age-related, or behavioral proxy variables should be monitored carefully.
    """)

    st.subheader("Computer Vision Limitation")
    st.write("""
    Image severity prediction can be affected by photo angle, lighting, occlusion,
    image quality, and whether the uploaded image shows all damaged areas.
    """)
