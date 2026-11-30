import os
import time
from dotenv import load_dotenv

# Read the .env file so the keys and model names become available to Python
load_dotenv()

print("--- 1. Are the keys there? ---")
for name in ["NVIDIA_API_KEY", "GEMINI_API_KEY", "NVIDIA_CHAT_MODEL", "NVIDIA_EMBED_MODEL", "GEMINI_MODEL"]:
    value = os.getenv(name)
    # We only print OK or MISSING, never the key itself
    print(f"{name}: {'OK' if value else 'MISSING'}")

print("\n--- 2. NVIDIA chat test (the nurse) ---")
chat_name = os.getenv("NVIDIA_CHAT_MODEL")
embed_name = os.getenv("NVIDIA_EMBED_MODEL")

# The mistake we just had: the same name in both lines
if chat_name == embed_name:
    print("STOP: the chat model and embed model have the SAME name in .env.")
    print("NVIDIA_CHAT_MODEL needs a chat model, like the lightning one.")
else:
    try:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        # temperature 0.2 = steady, careful answers (same as the course)
        llm = ChatNVIDIA(model=chat_name, temperature=0.2)

        start = time.time()
        reply = llm.invoke("In one short sentence, what does a triage nurse do?")
        print(reply.content)
        print(f"Latency: {time.time() - start:.2f}s")
    except Exception as e:
        print("NVIDIA test failed:", e)

print("\n--- 3. Gemini test ---")
try:
    # The new Google package (the old one has ended)
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    start = time.time()
    reply = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents="In one short sentence, what does a triage nurse do?",
        config=types.GenerateContentConfig(temperature=0.2),
    )
    print(reply.text)
    print(f"Latency: {time.time() - start:.2f}s")
except Exception as e:
    print("Gemini test failed:", e)