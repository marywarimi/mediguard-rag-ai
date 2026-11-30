import os
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

# Read the keys and model names from your .env file
load_dotenv()

# Connect to the embed model (the librarian). It reads NVIDIA_API_KEY by itself.
embedder = NVIDIAEmbeddings(model=os.getenv("NVIDIA_EMBED_MODEL"), truncate="END")

# This measures how close two lists of numbers are. Higher = closer in meaning.
def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    length_a = sum(x * x for x in a) ** 0.5
    length_b = sum(y * y for y in b) ** 0.5
    return dot / (length_a * length_b)

# The patient's question
question = "I have crushing chest pain"

# Three pages: one is right, two are wrong on purpose
pages = [
    "Chest pain or pressure radiating to arm, jaw, back, or neck is a cardiac emergency.",
    "Fever with stiff neck, severe headache or non-blanching rash needs emergency care.",
    "Recipe for baking a chocolate cake with butter and sugar.",
]

# embed_query is for the question, embed_documents is for the pages we search in
question_numbers = embedder.embed_query(question)
page_numbers = embedder.embed_documents(pages)

print("How many numbers describe one sentence:", len(question_numbers))
print()
for page, numbers in zip(pages, page_numbers):
    print(f"{similarity(question_numbers, numbers):.3f}  ->  {page[:60]}")