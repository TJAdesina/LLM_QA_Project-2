import os
import argparse
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

genai.configure(api_key=API_KEY)

def preprocess(text):
    return text.strip().lower()

def ask_gemini(question, model_name="gemini-2.0-flash"):
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(question)
        return response.text
    except Exception as e:
        return f"Error while calling Gemini API: {e}"

def list_models():
    models = genai.list_models()
    print("Available models supporting generateContent:")
    for m in models:
        if "generateContent" in m.supported_generation_methods:
            print(m.name, "->", m.supported_generation_methods)

def main():
    parser = argparse.ArgumentParser(description="Gemini LLM CLI Tool")
    parser.add_argument("--question", help="Question to ask the LLM")
    parser.add_argument("--list-models", action="store_true",
                        help="List available Gemini models and exit")
    args = parser.parse_args()

    if args.list_models:
        list_models()
        return

    if not args.question:
        print("Please give a question using --question")
        return

    original = args.question
    processed = preprocess(original)

    print("\n--- Input (original) ---")
    print(original)
    print("\n--- Processed (preprocessing applied) ---")
    print(processed)

    print("\nSending to Gemini...")
    answer = ask_gemini(processed)
    print("\n--- LLM Response ---")
    print(answer)

if __name__ == "__main__":
    main()
