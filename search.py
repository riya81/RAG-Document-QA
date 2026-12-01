
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from ingest import extract_text, split_into_chunks


# Step 1: Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)


# Step 2: Extract PDF text
text = extract_text("documents/inventory_report.pdf")


# Step 3: Split text into chunks
chunks = split_into_chunks(text)


# Step 4: Generate embeddings
embeddings = model.encode(
    chunks,
    convert_to_numpy=True,
    normalize_embeddings=True
)


# Step 5: Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings.astype("float32"))


# Step 6: Search function
def search_documents(question, top_k=2):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(
        query_embedding.astype("float32"),
        top_k
    )

    for i, idx in enumerate(indices[0]):

        if idx != -1:

            print("\nSimilarity score:", scores[0][i])

            print("\nRelevant document content:")
            print(chunks[idx])


# Step 7: Test search
if __name__ == "__main__":

    question = "What is the total inventory value?"

    search_documents(question,top_k=3)
