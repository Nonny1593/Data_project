import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json

# ===== ตั้งค่าเว็บ =====
st.set_page_config(
    page_title="Facebook Live Predictor",
    page_icon="📊",
    layout="centered"
)

# ===== โหลดโมเดล =====
@st.cache_resource
def load_model():
    model = joblib.load("model_artifacts/facebook_live_model.pkl")
    with open("model_artifacts/model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata

with st.spinner("กำลังโหลดโมเดล..."):
    model, metadata = load_model()

# ===== Sidebar =====
with st.sidebar:
    st.header("ℹ️ ข้อมูลโมเดล")
    st.write(f"**Model:** {metadata['model_type']}")
    st.write(f"**Accuracy:** {metadata['accuracy']*100:.2f}%")
    st.write(f"**Train samples:** {metadata['training_samples']}")

    st.divider()
    st.warning("โมเดลนี้ใช้ทำนายว่าโพสต์เป็น Video หรือไม่")

# ===== Header =====
st.title("📊 Facebook Live Post Predictor")
st.markdown("กรอกข้อมูล engagement ของโพสต์ เพื่อทำนายว่าเป็น Video หรือไม่")

st.divider()

# ===== Input =====
st.subheader("📥 กรอกข้อมูล")

col1, col2 = st.columns(2)

with col1:
    num_reactions = st.number_input("Reactions", 0, 1000000, 100)
    num_comments = st.number_input("Comments", 0, 1000000, 50)
    num_shares = st.number_input("Shares", 0, 1000000, 10)
    num_likes = st.number_input("Likes", 0, 1000000, 80)
    num_loves = st.number_input("Loves", 0, 1000000, 10)

with col2:
    num_wows = st.number_input("Wows", 0, 1000000, 5)
    num_hahas = st.number_input("Hahas", 0, 1000000, 3)
    num_sads = st.number_input("Sads", 0, 1000000, 1)
    num_angrys = st.number_input("Angrys", 0, 1000000, 1)

st.divider()

# ===== ปุ่ม =====
_, btn_col, _ = st.columns([1, 2, 1])

with btn_col:
    predict_button = st.button("🔍 Predict", use_container_width=True)

# ===== Prediction =====
if predict_button:

    # 🔥 ตรงนี้คือจุดที่แก้ (ใช้ DataFrame)
    input_data = pd.DataFrame([{
        "num_reactions": num_reactions,
        "num_comments": num_comments,
        "num_shares": num_shares,
        "num_likes": num_likes,
        "num_loves": num_loves,
        "num_wows": num_wows,
        "num_hahas": num_hahas,
        "num_sads": num_sads,
        "num_angrys": num_angrys
    }])

    with st.spinner("กำลังทำนาย..."):
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0]

    st.subheader("📊 ผลลัพธ์")

    if prediction == 1:
        st.success(f"📹 เป็น Video (Probability: {prob[1]*100:.2f}%)")
    else:
        st.info(f"📝 ไม่ใช่ Video (Probability: {prob[0]*100:.2f}%)")

    st.progress(float(prob[1]))

    # ===== แสดงข้อมูล =====
    with st.expander("📋 ดูข้อมูลที่กรอก"):
        df = pd.DataFrame({
            "Feature": [
                "Reactions", "Comments", "Shares",
                "Likes", "Loves", "Wows",
                "Hahas", "Sads", "Angrys"
            ],
            "Value": [
                num_reactions, num_comments, num_shares,
                num_likes, num_loves, num_wows,
                num_hahas, num_sads, num_angrys
            ]
        })
        st.dataframe(df, use_container_width=True)