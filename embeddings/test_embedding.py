
import numpy as np

from embeddings.embedding_model import ModernBERTEmbedding


# Initialize model
embedding_model = ModernBERTEmbedding()


# Test documents
documents = [
    "The heart pumps blood throughout the body.",
    "The heart circulates blood in the human body.",
    "Python is a popular programming language."
]


# Generate document embeddings
vectors = embedding_model.generate_embeddings(
    documents,
    input_type="document"
)


# Display results
print("\nEmbedding Results")

print("Number of documents:", len(documents))

print("Vector shape:", vectors.shape)


# Check valid numbers
assert np.isfinite(vectors).all()

# Check vector normalization
norms = np.linalg.norm(vectors, axis=1)

print("\nVector norms:")
print(norms)


# Calculate cosine similarity
similarity = vectors @ vectors.T

print("\nCosine Similarity Matrix:")
print(np.round(similarity, 3))


# Test query embedding
query = "How does the heart circulate blood?"

query_vector = embedding_model.generate_embeddings(
    [query],
    input_type="query"
)

print("\nQuery vector shape:", query_vector.shape)

print("\nAll embedding tests passed!")
