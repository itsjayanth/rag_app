"""
Test script for RAG API endpoints
Demonstrates how to interact with the FastAPI endpoints
"""

import requests
import json
from typing import Dict, Any


# API Configuration
BASE_URL = "http://localhost:8881"


def print_separator(title: str = ""):
    """Print a formatted separator"""
    print("\n" + "=" * 80)
    if title:
        print(f"  {title}")
        print("=" * 80)


def test_health_check():
    """Test the health check endpoint"""
    print_separator("Testing Health Check Endpoint")

    try:
        response = requests.get(f"{BASE_URL}/health")
        response.raise_for_status()

        data = response.json()
        print(f"✅ Status: {response.status_code}")
        print(f"📊 Response:")
        print(json.dumps(data, indent=2))

        return data

    except requests.exceptions.RequestException as e:
        print(f"❌ Error: {e}")
        return None


def test_ask_endpoint(query: str, top_k: int = None, min_score: float = None):
    """Test the /ask endpoint with a query"""
    print_separator(f"Testing /ask Endpoint")

    payload = {"query": query}
    if top_k:
        payload["top_k"] = top_k
    if min_score:
        payload["min_score"] = min_score

    print(f"📤 Request:")
    print(json.dumps(payload, indent=2))

    try:
        response = requests.post(
            f"{BASE_URL}/ask",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()

        data = response.json()
        print(f"\n✅ Status: {response.status_code}")
        print(f"\n📊 Response:")
        print(f"\n❓ Query: {data['query']}")
        print(f"\n💡 Answer:\n{data['response']}")
        print(f"\n📚 Sources ({data['context_used']} chunks used):")
        for i, source in enumerate(data['sources'], 1):
            print(f"   {i}. {source['source']} (score: {source['confidence_score']})")

        return data

    except requests.exceptions.RequestException as e:
        print(f"\n❌ Error: {e}")
        if hasattr(e.response, 'text'):
            print(f"Response: {e.response.text}")
        return None


def test_ask_simple_endpoint(query: str):
    """Test the /ask/simple endpoint (returns just the answer)"""
    print_separator("Testing /ask/simple Endpoint")

    payload = {"query": query}
    print(f"📤 Request:")
    print(json.dumps(payload, indent=2))

    try:
        response = requests.post(
            f"{BASE_URL}/ask/simple",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()

        data = response.json()
        print(f"\n✅ Status: {response.status_code}")
        print(f"\n📊 Response:")
        print(f"\n💡 Answer:\n{data['response']}")

        return data

    except requests.exceptions.RequestException as e:
        print(f"\n❌ Error: {e}")
        return None


def test_root_endpoint():
    """Test the root endpoint"""
    print_separator("Testing Root Endpoint")

    try:
        response = requests.get(BASE_URL)
        response.raise_for_status()

        data = response.json()
        print(f"✅ Status: {response.status_code}")
        print(f"📊 Response:")
        print(json.dumps(data, indent=2))

        return data

    except requests.exceptions.RequestException as e:
        print(f"❌ Error: {e}")
        return None


def run_all_tests():
    """Run all API tests"""
    print("\n")
    print("🚀" * 40)
    print("   RAG API - COMPREHENSIVE TEST SUITE")
    print("🚀" * 40)

    # Test 1: Root endpoint
    test_root_endpoint()

    # Test 2: Health check
    health = test_health_check()
    if not health or health.get('status') != 'healthy':
        print("\n⚠️  API is not healthy. Make sure the server is running!")
        print("   Run: python main_api.py")
        return

    # Test 3: Basic query with /ask
    test_ask_endpoint("What is the return policy for damaged items?")

    # Test 4: Query with custom parameters
    test_ask_endpoint(
        "How long does shipping take?",
        top_k=3,
        min_score=0.6
    )

    # Test 5: Simple endpoint
    test_ask_simple_endpoint("What payment methods do you accept?")

    # Test 6: Another query
    test_ask_endpoint("Can I cancel my order after placing it?")

    print_separator("✅ All Tests Completed")


def interactive_mode():
    """Interactive mode for testing queries"""
    print("\n")
    print("🔹" * 40)
    print("   RAG API - INTERACTIVE MODE")
    print("🔹" * 40)
    print("\nType your questions (or 'quit' to exit)")
    print("Example: What is the return policy?\n")

    while True:
        try:
            query = input("\n❓ Your question: ").strip()

            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break

            if not query:
                continue

            test_ask_endpoint(query)

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    import sys

    # Check if server is running
    try:
        requests.get(BASE_URL, timeout=2)
    except requests.exceptions.RequestException:
        print("❌ Cannot connect to API server!")
        print(f"   Make sure the server is running on {BASE_URL}")
        print("\n   Start the server with:")
        print("   python main_api.py")
        sys.exit(1)

    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "interactive" or sys.argv[1] == "-i":
            interactive_mode()
        else:
            # Use command line argument as query
            query = " ".join(sys.argv[1:])
            test_ask_endpoint(query)
    else:
        # Run all tests
        run_all_tests()

        # Offer interactive mode
        print("\n")
        response = input("Would you like to enter interactive mode? (y/n): ").strip().lower()
        if response == 'y':
            interactive_mode()

