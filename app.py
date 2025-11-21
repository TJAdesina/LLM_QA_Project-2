import os
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai

# -------------------------------
# Load Gemini API key
# -------------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("GEMINI_API_KEY not found in .env")
    st.stop()

genai.configure(api_key=API_KEY)

# -------------------------------
# Preprocessing function
# -------------------------------
def preprocess(text):
    return text.strip().lower()

# -------------------------------
# Ask Gemini LLM
# -------------------------------
def ask_gemini(question, model_name="gemini-2.0-flash"):
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(question)
        return response.text
    except Exception as e:
        return f"Error while calling Gemini API: {e}"

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("LLM Q&A Web GUI (Gemini)")

# User input
user_question = st.text_area("Enter your question here:")

if st.button("Ask LLM") and user_question:
    st.subheader("Processing...")

    # Preprocess
    processed_question = preprocess(user_question)
    st.markdown(f"**Processed question:** {processed_question}")

    # Send to LLM
    answer = ask_gemini(processed_question)
    st.subheader("LLM Response:")
    st.write(answer)
