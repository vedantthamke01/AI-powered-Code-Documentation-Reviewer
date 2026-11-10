from llm.nvidia_client import generate_answer


def main():

    question = "What is a Python function?"

    context_chunks = [
        {
            "text": """
            A Python function is a reusable block of code.
            Functions are defined using the def keyword.
            """
        }
    ]

    print("\nTesting NVIDIA LLM...\n",flush=True)

    try:
        answer = generate_answer(
            question=question,
            context_chunks=context_chunks
        )

        print("Question:")
        print(question)

        print("\nNVIDIA Answer:")
        print(answer)

        print("\nNVIDIA LLM test passed.")

    except Exception as error:
        print("\nNVIDIA LLM test failed:")
        print(error)


if __name__ == "__main__":
    main()