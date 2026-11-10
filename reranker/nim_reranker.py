import os
import requests

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NVIDIA_API_KEY")

MODEL_NAME = os.getenv(
    "NVIDIA_RERANKER_MODEL",
    "nvidia/nemotron-3.5-rerank-8b"
)

API_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/"
    "nvidia/nemotron-3.5-rerank-8b/reranking"
)


def rerank_documents(
    query,
    documents,
    top_k=5
):
    """
    Rerank retrieved documents using NVIDIA Nemotron.

    Args:
        query: User's question.
        documents: List of retrieved document dictionaries.
        top_k: Number of highest-ranked documents to return.

    Returns:
        Ranked document dictionaries with rerank_score.
    """

    if not API_KEY:
        raise ValueError(
            "NVIDIA_API_KEY is missing. Check your .env file."
        )

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not documents:
        return []

    if not 1 <= len(documents) <= 512:
        raise ValueError(
            "Nemotron accepts between 1 and 512 passages per request."
        )

    passages = []

    for document in documents:

        if isinstance(document, dict):
            text = document.get("text", "")
        else:
            text = str(document)

        passages.append({"text": text})

    payload = {
        "model": MODEL_NAME,
        "query": {
            "text": query
        },
        "passages": passages,
        "truncate": "END"
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            timeout=(15, 180)
        )

        response.raise_for_status()

        result = response.json()

        rankings = result.get("rankings")

        if not isinstance(rankings, list):
            raise ValueError(
                "NVIDIA response does not contain a valid rankings list."
            )

        ranked_documents = []

        for ranking in rankings:

            index = ranking["index"]
            score = ranking["logit"]

            if not isinstance(index, int):
                raise ValueError("Invalid ranking index.")

            if index < 0 or index >= len(documents):
                raise ValueError("NVIDIA returned an invalid passage index.")

            document = dict(documents[index])
            document["rerank_score"] = float(score)

            ranked_documents.append(document)

        ranked_documents.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return ranked_documents[:top_k]

    except requests.exceptions.HTTPError as error:
        raise RuntimeError(
            f"NVIDIA Reranker HTTP error: {error}\n"
            f"Response: {response.text}"
        ) from error

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"Could not connect to NVIDIA Reranker: {error}"
        ) from error

    except (KeyError, TypeError, IndexError) as error:
        raise RuntimeError(
            "Unexpected response format from NVIDIA Reranker."
        ) from error