from dotenv import load_dotenv
import os
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def generate_llm_explanation(label, rag_matches):
    if not rag_matches:
        return None

    context = ""
    for item in rag_matches:
        context += (
            f"Ingredient: {item['name']}\n"
            f"Type: {item['type']}\n"
            f"Risk Level: {item['risk_level']}\n"
            f"Description: {item['description']}\n"
            f"Regulatory Status: {item['regulatory_status']}\n\n"
        )

    prompt = f"""
You are a food safety assistant.

Explain why a food product is classified as "{label.upper()}".

Use ONLY the verified ingredient information below.
Do NOT add any new facts.

Verified Data:
{context}

Explain in 3–4 simple sentences.
"""

    try:
        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=prompt
        )
        return response.text
    except Exception:
        return None
