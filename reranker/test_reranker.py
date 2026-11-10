from reranker.nim_reranker import rerank_documents


def main():

    query = "How does Python handle exceptions?"

    documents = [
        {
            "text": """
            Python uses try and except blocks to handle exceptions.
            """
        },
        {
            "text": """
            HTML is used to structure web pages.
            """
        },
        {
            "text": """
            The finally block executes whether an exception occurs or not.
            """
        },
        {
            "text": """
            Python dictionaries store key-value pairs.
            """
        }
    ]

    print("\nTesting NVIDIA Nemotron Reranker...\n")

    try:
        results = rerank_documents(
            query=query,
            documents=documents,
            top_k=3
        )

        print("Query:")
        print(query)

        print("\nRanked Documents:\n")

        for rank, document in enumerate(results, start=1):

            print(f"Rank: {rank}")
            print(f"Score: {document['rerank_score']}")
            print(f"Text: {document['text']}")
            print("-" * 50)

        print("\nNemotron Reranker test passed.")

    except Exception as error:
        print("\nNemotron Reranker test failed:")
        print(error)


if __name__ == "__main__":
    main()