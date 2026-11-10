
from embeddings.embedding_model import ModernBERTEmbedding
from Vector_database.vector_store import VectorStore

# Initialize models
embedding_model = ModernBERTEmbedding()
vector_store = VectorStore()

# Sample document chunks
chunks = [
    {
        "text": "The heart pumps blood throughout the human body.",
        "metadata": {
            "source": "biology.txt",
            "page": 1,
            "chunk_id": 0
        }
    },
    {
        "text": "Python is a popular programming language.",
        "metadata": {
            "source": "python.txt",
            "page": 1,
            "chunk_id": 0
        }
    },
    {
        "text": "The brain controls thoughts, memory and movement.",
        "metadata": {
            "source": "biology.txt",
            "page": 2,
            "chunk_id": 1
        }
    }
]

# Generate document embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = embedding_model.generate_embeddings(
    texts,
    input_type="document"
)

# Store chunks and embeddings
vector_store.add_documents(chunks, embeddings)

# Search using a question
question = "Which organ pumps blood?"

query_embedding = embedding_model.generate_embeddings(
    [question],
    input_type="query"
)

results = vector_store.search(
    query_embedding,
    n_results=2
)

print("\nSearch Results:")

for result in results:
    print("\nText:", result["text"])
    print("Metadata:", result["metadata"])
    print("Distance:", result["distance"])

print("\nTotal stored chunks:", vector_store.count_documents())
