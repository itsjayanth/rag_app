"""
Example RAG Application - Question Answering with Pinecone and Gemini

This script demonstrates a complete RAG pipeline:
1. User inputs a query
2. Search Pinecone vector DB for top 3 semantically similar chunks
3. Combine retrieved chunks as context
4. Call Gemini LLM to answer the user query using context
5. Return the answer

Run: python rag_example.py
"""

from rag.rag_pipeline import RAGPipeline, generate_answer
from vector_db.db_utils import upsert_apple_data
from config.settings import settings


def main():
    """Main function demonstrating RAG pipeline usage."""

    print("=" * 80)
    print("RAG Application - Question Answering System")
    print("=" * 80)
    print()

    # Step 0: Ensure data is loaded (uncomment first time)
    print("Step 0: Loading sample data into Pinecone...")
    print("(Uncomment upsert_apple_data() if running for the first time)")
    # upsert_apple_data()  # Uncomment this line to load sample data
    print()

    # Initialize RAG pipeline with top 3 results
    print("Initializing RAG Pipeline...")
    print(f"- Vector DB: Pinecone (Index: {settings.PINECONE_INDEX_NAME})")
    print(f"- LLM: Google Gemini ({settings.GEMINI_MODEL})")
    print(f"- Retrieving top 3 chunks with >50% similarity")
    print()

    rag_pipeline = RAGPipeline(
        top_k=3,  # Retrieve top 3 chunks
        min_score=0.5  # Only use chunks with >50% similarity
    )

    # Example queries
    example_queries = [
        "What are the health benefits of eating apples?",
        "How do apples help with digestion?",
        "Where did apples originate from?",
        "Can apples help with diabetes?",
    ]

    print("=" * 80)
    print("Example Queries:")
    print("=" * 80)
    for i, q in enumerate(example_queries, 1):
        print(f"{i}. {q}")
    print()

    # Interactive mode
    print("=" * 80)
    print("Interactive Mode - Ask a Question!")
    print("=" * 80)
    print("Type 'quit' or 'exit' to stop")
    print()

    while True:
        # Get user input
        user_query = input("\n🔍 Your Question: ").strip()

        # Check for exit
        if user_query.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break

        if not user_query:
            print("⚠️  Please enter a question.")
            continue

        # Run RAG pipeline with verbose output
        print()
        result = rag_pipeline.query(user_query, verbose=True)

        # Show summary
        print("\n" + "=" * 80)
        print("Summary:")
        print("=" * 80)
        print(f"📊 Retrieved {result['num_chunks_retrieved']} relevant chunks")
        print(f"🤖 Model used: {result['model']}")
        print("=" * 80)


def simple_example():
    """Simple usage example without interactive mode."""

    print("\n=== Simple RAG Example ===\n")

    # Method 1: Using convenience function
    query = "What are the health benefits of apples?"
    print(f"Query: {query}\n")

    answer = generate_answer(query, top_k=3, min_score=0.5, verbose=True)

    print(f"\nFinal Answer:\n{answer}\n")


def programmatic_example():
    """Example showing programmatic usage without verbose output."""

    print("\n=== Programmatic Usage Example ===\n")

    # Initialize pipeline
    rag = RAGPipeline(top_k=3, min_score=0.5)

    # Run multiple queries
    queries = [
        "How do apples support digestive health?",
        "Are apples good for the immune system?",
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        result = rag.query(query, verbose=False)
        print(f"Answer: {result['answer']}")
        print(f"(Used {result['num_chunks_retrieved']} context chunks)")
        print("-" * 80)


if __name__ == "__main__":
    # Run interactive mode
    main()

    # Uncomment below to see other examples
    # simple_example()
    # programmatic_example()

