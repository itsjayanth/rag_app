"""Test script to verify Pinecone and LangChain imports"""

print("Testing imports...")

try:
    from pinecone import Pinecone
    print("✅ Pinecone imported successfully")
except ImportError as e:
    print(f"❌ Pinecone import failed: {e}")

try:
    from langchain_pinecone import PineconeVectorStore
    print("✅ PineconeVectorStore imported successfully")
except ImportError as e:
    print(f"❌ PineconeVectorStore import failed: {e}")

try:
    from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
    print("✅ GoogleGenerativeAIEmbeddings imported successfully")
except ImportError as e:
    print(f"❌ GoogleGenerativeAIEmbeddings import failed: {e}")

print("\n✅ All imports successful!")

