
# import os
# import io
# import faiss
# import numpy as np

# from dotenv import load_dotenv
# from groq import Groq
# from sentence_transformers import SentenceTransformer

# from ingest import extract_text, split_into_chunks


# load_dotenv()

# client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# from functools import lru_cache

# @lru_cache(maxsize=1)
# def get_embedding_model():

#     print("Loading embedding model...")

#     return SentenceTransformer(
#         "all-MiniLM-L6-v2",
#         device="cpu"
#     )


# # Build document search index
# def build_retriever(pdf_bytes):

#     pdf_file = io.BytesIO(pdf_bytes)

#     text = extract_text(pdf_file)

#     chunks = split_into_chunks(
#         text,
#         chunk_size=800,
#         overlap=150
#     )

#     if not chunks:
#         raise ValueError("No readable text found in PDF.")

#     model = get_embedding_model()

#     embeddings = model.encode(
#     chunks,
#     batch_size=1,
#     convert_to_numpy=True,
#     normalize_embeddings=True,
#     show_progress_bar=False
#     ).astype("float32")

#     index = faiss.IndexFlatIP(embeddings.shape[1])

#     index.add(embeddings)

#     return chunks, index


# # Retrieve relevant information
# # Retrieve relevant information
# def retrieve_context(question, chunks, index, top_k=3):

#     model = get_embedding_model()

#     query_embedding = model.encode(
#         [question],
#         batch_size=1,
#         convert_to_numpy=True,
#         normalize_embeddings=True,
#         show_progress_bar=False
#     ).astype("float32")

#     k = min(top_k, len(chunks))

#     scores, indices = index.search(query_embedding, k)

#     results = []

#     for idx in indices[0]:
#         if idx != -1:
#             results.append(chunks[idx])

#     return "\n\n".join(results)


# # Generate AI answer
# def generate_answer(question, chunks, index):

#     context = retrieve_context(
#         question,
#         chunks,
#         index
#     )

#     prompt = f"""
#     Answer using only the provided document context.

#     If the information is unavailable, say so clearly.

#     Context:
#     {context}

#     Question:
#     {question}
#     """

#     response = client.chat.completions.create(

#         model="openai/gpt-oss-20b",

#         messages=[
#             {
#                 "role": "system",
#                 "content": "You are a helpful document question-answering assistant."
#             },
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ],

#         max_completion_tokens=800,
#         include_reasoning=False
#     )

#     return response.choices[0].message.content


import streamlit as st
from llm import build_retriever, generate_answer

st.set_page_config(
    page_title="Inventory AI Assistant",
    page_icon="📦"
)

st.title("📦 Inventory AI Assistant")
st.caption("Upload a PDF and ask questions about its contents.")

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    if (
        "file_name" not in st.session_state
        or st.session_state.file_name != uploaded_file.name
        or st.session_state.get("pdf_bytes") != pdf_bytes
    ):

        with st.spinner("Processing your PDF..."):

            try:
                chunks, index = build_retriever(pdf_bytes)

                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.file_name = uploaded_file.name
                st.session_state.pdf_bytes = pdf_bytes
                st.session_state.messages = []

            except Exception as e:
                st.error(f"PDF processing failed: {e}")
                st.stop()

    st.success(
        f"Document ready! {len(st.session_state.chunks)} chunks indexed."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your document...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Finding your answer..."):

                try:
                    answer = generate_answer(
                        question,
                        st.session_state.chunks,
                        st.session_state.index
                    )

                    st.markdown(answer)

                except Exception as e:
                    answer = "Unable to generate an answer."
                    st.error(str(e))

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

else:
    st.info("Please upload a PDF document to start chatting.")
