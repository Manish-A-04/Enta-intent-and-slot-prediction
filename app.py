import json
import streamlit as st
from src.inference import JointNLUPipeline

MODEL_DIR = "outputs/best_model"
TOKENIZER_PATH = "tokenizer/spm_bilingual.model"
INTENT_LABELS = "tokenizer/intent_labels.json"
SLOT_LABELS = "tokenizer/slot_labels.json"
st.set_page_config(page_title="Enta Intent & Slot Inferencer", layout="centered")

@st.cache_resource
def load_pipeline():
    return JointNLUPipeline(MODEL_DIR, TOKENIZER_PATH, INTENT_LABELS, SLOT_LABELS)

st.title("Joint NLU Inference")
st.write("Type an sentence in English or Tamil to predict its intent and slots.")

try:
    pipeline = load_pipeline()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

text = st.text_input("Enter text:", placeholder="e.g., set an alarm for 7 am tomorrow")
if st.button("Predict") or text:
    if text.strip():
        with st.spinner("Predicting..."):
            result = pipeline.predict(text)
        st.subheader("Intent")
        st.success(f"**{result['intent']['label']}** (Confidence: {result['intent']['confidence']})")
        st.subheader("Slots")
        if result["slots"]:
            st.table(result["slots"])
        else:
            st.info("No slots found in this utterance.")
        with st.expander("Raw Output JSON"):
            st.json(result)
