from pinecone import Pinecone
from config.settings import settings

pc = Pinecone(api_key=settings.PINECONE_API_KEY)

index = pc.Index("rag-app")


def upsert_apple_data(namespace="example-namespace"):
    """Upsert sample apple-related data into the vector database."""
    records = [
        {
            "_id": "rec1",
            "text": "Apples are a great source of dietary fiber, which supports digestion and helps maintain a healthy gut.",
            "category": "digestive system",
        },
        {
            "_id": "rec2",
            "text": "Apples originated in Central Asia and have been cultivated for thousands of years, with over 7,500 varieties available today.",
            "category": "cultivation",
        },
        {
            "_id": "rec3",
            "text": "Rich in vitamin C and other antioxidants, apples contribute to immune health and may reduce the risk of chronic diseases.",
            "category": "immune system",
        },
        {
            "_id": "rec4",
            "text": "The high fiber content in apples can also help regulate blood sugar levels, making them a favorable snack for people with diabetes.",
            "category": "endocrine system",
        },
    ]

    index.upsert_records(namespace, records)
    print(f"Successfully upserted {len(records)} records to namespace '{namespace}'")


def search_records(search_query, namespace="example-namespace", top_k=10):
    """
    Search for semantically similar records in the vector database.

    Args:
        search_query: The text query to search for
        namespace: The namespace to search in
        top_k: Number of top results to return

    Returns:
        List of search results with their scores
    """
    results = index.search(
        namespace=namespace,
        query={
            "top_k": top_k,
            "inputs": {
                'text': search_query
            }
        }
    )

    return results


def get_top_result(search_query, namespace="example-namespace", min_score=0.5):
    """
    Get the top matching result from the search if it meets the minimum score threshold.

    Args:
        search_query: The text query to search for
        namespace: The namespace to search in
        min_score: Minimum similarity score threshold (default 0.5 for 50%)

    Returns:
        The top result dict or None if no results found or score below threshold
    """
    results = search_records(search_query, namespace=namespace, top_k=1)

    if "result" in results and "hits" in results["result"] and len(results["result"]["hits"]) > 0:
        top_result = results["result"]["hits"][0]
        score = top_result.get("_score", 0)

        # Only return if score is above threshold
        if score >= min_score:
            return top_result
        else:
            print(f"\n⚠️  Top result score ({score:.4f}) is below threshold ({min_score}). No sufficient similarity found.")
            return None

    return None


def print_top_result(top_result):
    """Print the top result in a readable format."""
    if top_result:
        text = top_result.get("fields", {}).get("text", top_result.get("fields", {}).get("chunk_text", "N/A"))
        score = top_result.get("_score", 0)
        category = top_result.get("fields", {}).get("category", "N/A")

        print("\n" + "=" * 80)
        print("TOP RESULT:")
        print("=" * 80)
        print(f"Category: {category}")
        print(f"Text: {text}")
        print(f"Semantic Similarity Score: {score:.4f} ({score*100:.2f}%)")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("NO SIMILAR RESULTS FOUND")
        print("=" * 80)


def print_search_results(results, min_score=0.5):
    """Print search results in a readable format, filtering by minimum score."""
    if "result" in results and "hits" in results["result"]:
        # Filter results by minimum score
        filtered_results = [r for r in results["result"]["hits"] if r.get("_score", 0) >= min_score]

        if filtered_results:
            print(f"\nFound {len(filtered_results)} results above {min_score*100:.0f}% similarity:\n")
            print("-" * 80)
            for idx, result in enumerate(filtered_results, 1):
                text = result.get("fields", {}).get("text", result.get("fields", {}).get("chunk_text", "N/A"))
                score = result.get("_score", 0)
                category = result.get("fields", {}).get("category", "N/A")

                print(f"Result {idx}:")
                print(f"Category: {category}")
                print(f"Text: {text}")
                print(f"Semantic Similarity Score: {score:.4f} ({score*100:.2f}%)")
                print("-" * 80)
        else:
            print(f"\n⚠️  No results found with similarity above {min_score*100:.0f}%")
    else:
        print("No results found")


if __name__ == "__main__":
    # Upsert the data
   # upsert_apple_data()

    # Search with a relatable query about health benefits
    search_query = "cars can dance"

    print(f"\nSearching for: '{search_query}'\n")
    results = search_records(search_query, top_k=10)
 #   print_search_results(results)

    top_result = get_top_result(search_query)
    print_top_result(top_result)
