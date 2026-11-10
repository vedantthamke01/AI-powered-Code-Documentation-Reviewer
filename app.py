
import streamlit as st

from document_processing.document_loader import load_document
from document_processing.chunking import chunk_documents

from embeddings.embedding_model import ModernBERTEmbedding
from Vector_database.vector_store import VectorStore

from reranker.nim_reranker import rerank_documents
from llm.nvidia_client import generate_answer


# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI Code & Documentation Reviewer",
    page_icon="🤖",
    layout="wide"
)

st.title("AI-Powered Code & Documentation Reviewer")

st.write(
    "Upload documents or source code, process them, "
    "and ask questions using AI-powered RAG."
)


# ---------------------------------
# 2. LOAD AI COMPONENTS
# ---------------------------------

@st.cache_resource
def load_ai_components():

    embedding_model = ModernBERTEmbedding()
    vector_store = VectorStore()

    return embedding_model, vector_store


# ---------------------------------
# 3. FILE UPLOADER
# ---------------------------------

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=[
        "pdf", "txt", "md",
        "py", "js", "ts",
        "java", "cpp", "c",
        "html", "css", "sql"
    ],
    accept_multiple_files=True
)


# ---------------------------------
# 4. PROCESS DOCUMENTS
# ---------------------------------

if uploaded_files:

    st.subheader("Document Processing")

    if st.button("Process Documents", type="primary"):

        all_documents = []

        with st.spinner("Extracting document contents..."):

            for uploaded_file in uploaded_files:

                try:
                    documents = load_document(uploaded_file)
                    all_documents.extend(documents)

                    st.success(
                        f"Processed: {uploaded_file.name}"
                    )

                except Exception as error:
                    st.error(
                        f"Error processing {uploaded_file.name}: {error}"
                    )

        if all_documents:

            all_chunks = chunk_documents(all_documents)

            try:
                with st.spinner(
                    "Generating embeddings and storing documents..."
                ):

                    embedding_model, vector_store = load_ai_components()

                    texts = [
                        chunk["text"]
                        for chunk in all_chunks
                    ]

                    embeddings = embedding_model.generate_embeddings(
                        texts,
                        input_type="document"
                    )

                    vector_store.add_documents(
                        all_chunks,
                        embeddings
                    )

                st.session_state["documents"] = all_documents
                st.session_state["chunks"] = all_chunks
                st.session_state["processed"] = True

                st.success(
                    "Documents stored successfully!"
                )

            except Exception as error:
                st.error(f"Document storage error: {error}")

        else:
            st.warning("No readable text was extracted.")


# ---------------------------------
# 5. PROCESSING STATISTICS
# ---------------------------------

if st.session_state.get("processed", False):

    documents = st.session_state["documents"]
    chunks = st.session_state["chunks"]

    st.divider()
    st.subheader("Processing Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Extracted Sections", len(documents))
    col2.metric("Generated Chunks", len(chunks))

    embedding_model, vector_store = load_ai_components()

    col3.metric(
        "Database Chunks",
        vector_store.count_documents()
    )


# ---------------------------------
# 6. DOCUMENT PREVIEW
# ---------------------------------

if st.session_state.get("processed", False):

    st.subheader("Extracted Content")

    for document in st.session_state["documents"]:

        source = document["metadata"].get(
            "source",
            "Unknown source"
        )

        with st.expander(f"Source: {source}"):

            st.text(document["text"][:2000])

    st.subheader("Generated Chunks")

    for index, chunk in enumerate(st.session_state["chunks"]):

        with st.expander(f"Chunk {index + 1}"):

            st.write(chunk["text"])
            st.json(chunk["metadata"])


# ---------------------------------
# 7. RAG QUESTION AND CODE REVIEW
# ---------------------------------

if st.session_state.get("processed", False):

    st.divider()
    st.header("Ask Your Documents")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What does this code do?"
    )

    task = st.selectbox(
        "Choose analysis type",
        ["question", "code_review"],
        format_func=lambda value: (
            "Ask a Question" if value == "question"
            else "Code Review"
        )
    )

    top_k = st.slider(
        "Number of final relevant chunks",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Ask NVIDIA AI", type="primary"):

        if question.strip():

            try:
                embedding_model, vector_store = load_ai_components()

                # STEP 1: Generate query embedding

                with st.spinner("Understanding your question..."):

                    query_embedding = (
                        embedding_model.generate_embeddings(
                            [question],
                            input_type="query"
                        )
                    )

                # STEP 2: Retrieve candidate chunks from ChromaDB

                with st.spinner("Searching ChromaDB..."):

                    total_chunks = vector_store.count_documents()

                    candidate_count = min(
                        total_chunks,
                        max(top_k * 3, 10)
                    )

                    if candidate_count == 0:
                        st.warning("Your database is empty.")
                        st.stop()

                    retrieved_results = vector_store.search(
                        query_embedding,
                        n_results=candidate_count
                    )

                # STEP 3: Rerank candidates using Nemotron

                with st.spinner(
                    "Nemotron is ranking relevant documents..."
                ):

                    reranked_results = rerank_documents(
                        query=question,
                        documents=retrieved_results,
                        top_k=top_k
                    )

                if not reranked_results:
                    st.warning(
                        "No relevant information was found."
                    )
                    st.stop()

                # STEP 4: Generate answer using NVIDIA LLM

                with st.spinner(
                    "NVIDIA LLM is generating your answer..."
                ):

                    answer = generate_answer(
                        question=question,
                        context_chunks=reranked_results,
                        task=task
                    )

                # STEP 5: Display answer

                st.subheader("NVIDIA Generated Answer")

                st.markdown(answer)

                # STEP 6: Display reranked sources

                st.divider()
                st.subheader("Reranked Sources")

                for index, result in enumerate(
                    reranked_results,
                    start=1
                ):

                    metadata = result.get("metadata", {})

                    source = metadata.get(
                        "source",
                        "Unknown source"
                    )

                    score = result.get(
                        "rerank_score",
                        0
                    )

                    with st.expander(
                        f"Rank {index}: {source}"
                    ):

                        st.write(result["text"])

                        st.caption(
                            f"Nemotron relevance score: {score:.4f}"
                        )

                        if "distance" in result:
                            st.caption(
                                f"ChromaDB distance: "
                                f"{result['distance']:.4f}"
                            )

                        st.json(metadata)

                st.success(
                    "RAG pipeline completed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Pipeline error: {error}"
                )

        else:

            st.warning("Please enter a question.")
