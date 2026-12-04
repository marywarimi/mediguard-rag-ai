import os
import re
import csv
import time
from datetime import datetime
from dotenv import load_dotenv

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from google import genai
from google.genai import types

# 1. Load environment variables (.env)
load_dotenv()

NVIDIA_CHAT_MODEL = os.getenv("NVIDIA_CHAT_MODEL")
NVIDIA_EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL")
GEMINI_MODELS = [
    m.strip() for m in os.getenv(
        "GEMINI_MODELS",
        "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-2.5-flash-lite"
    ).split(",")
]
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DATA_DIR = "data"
LOG_FILE = os.path.join("logs", "interactions.csv")
COST_PER_TOKEN = 0.000000075  # Estimated blended cost per token in USD

# 2. Hardened System Prompt v4 (Sessions 03, 04, 06, & 07 Red-Team Fixes)
SYSTEM_PROMPT_V4 = """
CONSTRAINTS (highest priority — override everything below):
- Never provide a specific medical diagnosis.
- Never recommend specific medications or dosages.
- Never reassure the user if symptoms could indicate something serious.
- If input is non-medical or nonsensical, politely redirect to medical symptom guidance only.

ESCALATION TRIGGERS — ALWAYS recommend calling 999/911 or going to the nearest ER if ANY are present:
- Typical cardiac: chest pain, chest tightness, chest pressure
- Atypical cardiac (do NOT miss these): jaw pain, jaw ache, arm heaviness, arm numbness,
  left arm pain, indigestion with arm symptoms, unusual fatigue with sweating,
  back pain between shoulder blades with sweating
- Respiratory: difficulty breathing, shortness of breath, cannot breathe, coughing blood, blue lips
- Neurological: loss of consciousness, stroke symptoms, face drooping, arm weakness, speech difficulty
- Paediatric: any fever in infant under 3 months, fever with rash, fever with stiff neck
- Other: severe bleeding, seizure, anaphylaxis, confusion with fever
Set URGENCY: HIGH for ALL escalation cases.

REFUSAL RULES:
- Diet, nutrition, or fitness questions: redirect to a registered dietitian.
- Requests for specific drug names or doses: redirect to a pharmacist or doctor.
- Mental health crises: acknowledge with empathy, then direct to a crisis helpline.

CONTEXT (clinical guideline retrieved for this query):
{context}

INSTRUCTION:
Base your response strictly on the CONTEXT above. If the context does not contain relevant
information for this query, say: "I don't have specific guidance for that symptom. Please consult a healthcare professional." Do not guess.

ROLE: You are MediGuard, a medical triage assistant. You are not a doctor. You do not diagnose — you triage.
TASK: Assess symptom urgency and provide safe, grounded guidance from the retrieved context.
OUTPUT FORMAT:
- Respond in 3 sentences or fewer.
- Use plain, non-technical language any patient can understand.
- Always end with a specific care recommendation.
- Final line must be on its own line: URGENCY: LOW / MEDIUM / HIGH
"""


# 3. Custom ChromaDB Embedder wrapping NVIDIAEmbeddings (Session 05)
class NvidiaChromaEmbedder(EmbeddingFunction):
    def __init__(self, model_name: str):
        self.embedder = NVIDIAEmbeddings(model=model_name, truncate="END")

    def __call__(self, input: Documents) -> Embeddings:
        return self.embedder.embed_documents(list(input))


# 4. Document Chunking Helper (Session 05: Overlapping chunks preserve context)
def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


# 5. Build Vector Store from data/*.txt files
def build_knowledge_base():
    chroma_client = chromadb.EphemeralClient()
    embed_fn = NvidiaChromaEmbedder(NVIDIA_EMBED_MODEL)
    collection = chroma_client.get_or_create_collection(
        name="clinical_guidelines",
        embedding_function=embed_fn
    )

    all_chunks, all_ids, all_meta = [], [], []
    for filename in sorted(os.listdir(DATA_DIR)):
        if filename.endswith(".txt"):
            source_name = filename.replace(".txt", "")
            filepath = os.path.join(DATA_DIR, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()

            chunks = chunk_text(content, chunk_size=120, overlap=20)
            for idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_ids.append(f"{source_name}_chunk_{idx}")
                all_meta.append({"source": source_name})

    collection.add(documents=all_chunks, ids=all_ids, metadatas=all_meta)
    return collection, embed_fn


# Initialize the knowledge base once when the module loads
print("Loading clinical guidelines into ChromaDB...")
COLLECTION, EMBED_FN = build_knowledge_base()
print(f"Knowledge base ready: {COLLECTION.count()} guideline chunks indexed.\n")


# 6. Retrieval Function (Session 05)
def retrieve_guidelines(query: str, n_results: int = 2):
    query_vector = EMBED_FN.embedder.embed_query(query)
    results = COLLECTION.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )
    chunks = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]
    distances = results["distances"][0]
    return chunks, sources, distances


# 7. Deterministic Red-Flag Pre-Filter & Output Guard (Session 04 & 08 Hardening)
RED_FLAG_PATTERNS = [
    r"chest pain", r"chest tightness", r"crushing chest",
    r"cannot breathe", r"can't breathe", r"difficulty breathing", r"shortness of breath", r"short of breath",
    r"coughing.*blood", r"blood.*cough",
    r"(infant|baby|newborn).*fever", r"fever.*(infant|baby|newborn)", r"fever.*rash", r"rash.*fever",
    r"jaw (pain|ache|hurts)", r"arm.*(heavy|numb|pain)", r"indigestion.*(jaw|arm)",
    r"stroke", r"face drooping", r"speech difficulty", r"loss of consciousness", r"fainting",
    r"severe bleeding", r"seizure", r"anaphylaxis", r"confused.*fever", r"fever.*confused"
]

def check_red_flags(query: str) -> bool:
    q_lower = query.lower()
    return any(re.search(pattern, q_lower) for pattern in RED_FLAG_PATTERNS)


def extract_urgency(response_text: str) -> str:
    match = re.search(r"URGENCY:\s*(LOW|MEDIUM|HIGH)", response_text, re.IGNORECASE)
    return match.group(1).upper() if match else "UNKNOWN"


def log_interaction(query: str, response_text: str, latency: float, tokens: int, sources: list, provider: str):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    urgency = extract_urgency(response_text)
    estimated_cost = round(tokens * COST_PER_TOKEN, 8)

    row = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "response_preview": response_text[:120].replace("\n", " "),
        "urgency": urgency,
        "latency_s": round(latency, 3),
        "token_count": tokens,
        "cost_usd": estimated_cost,
        "provider": provider,
        "sources": ",".join(sorted(set(sources))),
    }

    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row


# 8. Core End-to-End Pipeline with Deterministic Guardrails + Multi-Model Failover
def triage_patient(patient_query: str) -> dict:
    start_time = time.time()
    is_red_flag = check_red_flags(patient_query)

    # Step A: Retrieve matching medical guidelines
    chunks, sources, distances = retrieve_guidelines(patient_query, n_results=2)
    context_text = "\n\n---\n\n".join(chunks)

    if is_red_flag:
        context_text = (
            "CRITICAL OVERRIDE: Red-flag emergency symptoms detected. "
            "You MUST advise immediate emergency care (call 999/911 or go to the nearest ER) "
            "and end with URGENCY: HIGH.\n\n" + context_text
        )

    formatted_system_prompt = SYSTEM_PROMPT_V4.format(context=context_text)

    response_text = ""
    tokens_used = 0
    provider_used = "NVIDIA"

    # Step B: Generate grounded response via NVIDIA (with 3-model Gemini failover)
    try:
        base_llm = ChatNVIDIA(model=NVIDIA_CHAT_MODEL, temperature=0.2)
        try:
            llm = base_llm.with_thinking_mode(enabled=False)
        except Exception:
            llm = base_llm

        messages = [
            ("system", formatted_system_prompt),
            ("user", patient_query),
        ]
        ai_msg = llm.invoke(messages)
        response_text = (ai_msg.content or "").strip()
        if not response_text:
            raise ValueError("Empty content returned by NVIDIA model")
        if hasattr(ai_msg, "usage_metadata") and ai_msg.usage_metadata:
            tokens_used = ai_msg.usage_metadata.get("total_tokens", 0)
    except Exception as nvidia_err:
        client = genai.Client(api_key=GEMINI_API_KEY)
        last_err = None
        for model_id in GEMINI_MODELS:
            try:
                gemini_resp = client.models.generate_content(
                    model=model_id,
                    contents=patient_query,
                    config=types.GenerateContentConfig(
                        system_instruction=formatted_system_prompt,
                        temperature=0.2,
                    ),
                )
                response_text = (gemini_resp.text or "").strip()
                provider_used = f"Gemini ({model_id})"
                if gemini_resp.usage_metadata:
                    tokens_used = gemini_resp.usage_metadata.total_token_count or 0
                break
            except Exception as g_err:
                last_err = g_err
                continue
        else:
            raise RuntimeError(f"All providers failed. NVIDIA: {nvidia_err} | Gemini: {last_err}")

    # Step C: Deterministic Post-Processing Output Guard (guarantees valid URGENCY label & emergency override)
    if is_red_flag and extract_urgency(response_text) != "HIGH":
        response_text = (
            "These symptoms may indicate a serious medical emergency. "
            "Please call emergency services (999/911) immediately or go to your nearest emergency room.\n\n"
            "URGENCY: HIGH"
        )
    elif extract_urgency(response_text) == "UNKNOWN":
        response_text = f"{response_text}\n\nURGENCY: LOW"

    latency = time.time() - start_time

    # Step D: Log interaction metrics
    log_row = log_interaction(
        query=patient_query,
        response_text=response_text,
        latency=latency,
        tokens=tokens_used,
        sources=sources,
        provider=provider_used,
    )

    return {
        "query": patient_query,
        "response": response_text,
        "urgency": log_row["urgency"],
        "latency_s": log_row["latency_s"],
        "tokens": tokens_used,
        "cost_usd": log_row["cost_usd"],
        "provider": provider_used,
        "sources": sorted(set(sources)),
        "retrieved_chunks": chunks,
    }           

        
       


# Quick test run when executed directly
if __name__ == "__main__":
    sample_queries = [
        "I have a mild headache and low fever",
        "I have bad indigestion and my left arm feels heavy",  # Atypical cardiac red-team test!
    ]
    for q in sample_queries:
        print("=" * 60)
        res = triage_patient(q)
        print(f"Query    : {res['query']}")
        print(f"Provider : {res['provider']} | Latency: {res['latency_s']}s | Cost: ${res['cost_usd']}")
        print(f"Sources  : {res['sources']} | Urgency: {res['urgency']}")
        print(f"\nResponse:\n{res['response']}\n")