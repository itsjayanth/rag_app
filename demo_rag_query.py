"""
Demo script to showcase RAG Query Service functionality
"""

from lang_chain_study.rag_query_service import RAGQueryService, get_answer_from_query
from config.settings import settings


def demo_basic_usage():
    """Demonstrate basic usage with the convenience function"""
    print("=" * 80)
    print("🎯 DEMO 1: Basic Usage with Convenience Function")
    print("=" * 80)

    # Simple one-line query
    query = "What is the return policy for damaged items?"
    response = get_answer_from_query(query)

    print(f"\n❓ Question: {query}")
    print(f"\n💡 Answer:\n{response.answer}")
    print(f"\n📚 Retrieved {len(response.context_chunks)} relevant chunks")


def demo_service_class():
    """Demonstrate using the RAGQueryService class for multiple queries"""
    print("\n\n" + "=" * 80)
    print("🎯 DEMO 2: Using RAGQueryService Class for Multiple Queries")
    print("=" * 80)

    # Initialize service once for multiple queries
    rag_service = RAGQueryService(
        gemini_api_key=settings.GEMINI_API_KEY,
        pinecone_api_key=settings.PINECONE_API_KEY,
        index_name="store-policies-gemini",
        namespace="store-policies",
        top_k=3,  # Get top 3 chunks
        min_similarity_score=0.6  # Higher threshold
    )

    queries = [
        "How long does shipping take?",
        "What payment methods are accepted?",
    ]

    for query in queries:
        print("\n" + "-" * 80)
        response = rag_service.get_answer_from_query(query)

        print(f"\n❓ Question: {query}")
        print(f"\n💡 Answer:\n{response.answer}")
        print(f"\n📊 Confidence Scores: {[f'{score:.3f}' for score in response.confidence_scores]}")


def demo_detailed_response():
    """Demonstrate accessing detailed response information"""
    print("\n\n" + "=" * 80)
    print("🎯 DEMO 3: Detailed Response Analysis")
    print("=" * 80)

    query = "Can I cancel my order?"
    response = get_answer_from_query(query, top_k=5)

    print(f"\n❓ Question: {query}")
    print(f"\n💡 Answer:\n{response.answer}")

    print(f"\n📚 Context Chunks Retrieved: {len(response.context_chunks)}")
    for i, (chunk, source, score) in enumerate(zip(
        response.context_chunks,
        response.sources,
        response.confidence_scores
    ), 1):
        print(f"\n  [{i}] Score: {score:.3f}")
        print(f"      Source: {source}")
        print(f"      Preview: {chunk[:150]}...")


if __name__ == "__main__":
    print("\n")
    print("🚀" * 40)
    print("   RAG QUERY SERVICE - DEMO")
    print("🚀" * 40)

    try:
        # Run all demos
        demo_basic_usage()
        demo_service_class()
        demo_detailed_response()

        print("\n\n" + "=" * 80)
        print("✅ All demos completed successfully!")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure:")
        print("  1. Pinecone index 'store-policies-gemini' exists")
        print("  2. Documents have been embedded and uploaded")
        print("  3. API keys are configured in .env file")

