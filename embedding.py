
from sentence_transformers import SentenceTransformer
from ingest import extract_text, split_into_chunks

# Load a lightweight embedding model
model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

# Extract PDF text
text = extract_text("documents/inventory_report.pdf")

# Split text into chunks
chunks = split_into_chunks(text)

# Generate embeddings
embeddings = model.encode(
    chunks,
    batch_size=4,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Embeddings generated successfully!")

print("Number of chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nFirst embedding:")
print(embeddings[0][:10])
