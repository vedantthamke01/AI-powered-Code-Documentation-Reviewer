def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Splits text into chunks of maximum size, trying to respect word boundaries."""
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            space_position = text.rfind(" ", start, end)
            # Ensure the space isn't too far back (at least 60% into the chunk size)
            if space_position > start + (chunk_size * 0.6):
                end = space_position

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - overlap, start + 1)

    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Processes a list of documents and flattens them into chunked dictionaries."""
    all_chunks = []

    for document in documents:
        text = document.get("text", "")
        metadata = document.get("metadata", {})

        chunks = chunk_text(text)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    **metadata,
                    "chunk_id": index
                }
            })

    return all_chunks
