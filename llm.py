
import os
import io
import faiss
import numpy as np

from functools import lru_cache
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from ingest import extract_text, split_into_chunks


# 1. Load API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found. Check your .env file.")

client = Groq(api_key=api_key)


# 2. Load and cache embedding model
@lru_cache(maxsize=1)
def get_embedding_model():

    print("Loading embedding model...")

    return SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )


# 3. Build document search index
def build_retriever(pdf_bytes):

    pdf_file = io.BytesIO(pdf_bytes)

    text = extract_text(pdf_file)

    chunks = split_into_chunks(
        text,
        chunk_size=800,
        overlap=150
    )

    if not chunks:
        raise ValueError("No readable text found in PDF.")

    model = get_embedding_model()

    embeddings = model.encode(
        chunks,
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])

    index.add(embeddings)

    return chunks, index


# 4. Retrieve relevant information
def retrieve_context(question, chunks, index, top_k=3):

    model = get_embedding_model()

    query_embedding = model.encode(
        [question],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    k = min(top_k, len(chunks))

    scores, indices = index.search(query_embedding, k)

    results = []

    for idx in indices[0]:

        if idx != -1:
            results.append(chunks[idx])

    return "\n\n".join(results)


# 5. Generate AI answer using Groq
def generate_answer(question, chunks, index):

    context = retrieve_context(
        question,
        chunks,
        index
    )

    prompt = f"""
    Answer the question using only the provided document context.

    If the answer is not available in the context,
    clearly say that the information is not available.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.chat.completions.create(

        model="openai/gpt-oss-20b",

        messages=[
            {
                "role": "system",
                "content": "You are an inventory assistant. Answer clearly using the supplied document context only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        max_completion_tokens=800,
        include_reasoning=False
    )

    answer = response.choices[0].message.content

    if not answer:
        return "The model did not generate a response. Please try again."

    return answer
