
import chromadb


class VectorStore:

    def __init__(self):
        # Create a persistent database on disk
        self.client = chromadb.PersistentClient(
            path="./chroma_db"
        )

        # Create or load our collection
        self.collection = self.client.get_or_create_collection(
            name="document_collection",
            metadata={"hnsw:space": "cosine"}
        )

        print("ChromaDB initialized successfully!")

    def add_documents(self, chunks, embeddings):

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match.")

        if not chunks:
            return

        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(chunks):

            metadata = chunk["metadata"]

            # Generate a unique ID using source and chunk number
            document_id = (
                f"{metadata.get('source', 'unknown')}_"
                f"{metadata.get('page', 0)}_"
                f"{metadata.get('chunk_id', index)}"
            )

            ids.append(document_id)
            documents.append(chunk["text"])

            # ChromaDB metadata must contain supported scalar values
            clean_metadata = {
                key: value
                for key, value in metadata.items()
                if isinstance(value, (str, int, float, bool))
            }

            metadatas.append(clean_metadata)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"Stored {len(documents)} chunks successfully!")

    def search(self, query_embedding, n_results=3):

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(n_results, self.collection.count())
        )

        retrieved_chunks = []

        for index, document in enumerate(results["documents"][0]):

            retrieved_chunks.append({
                "text": document,
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index]
            })

        return retrieved_chunks

    def count_documents(self):
        return self.collection.count()
