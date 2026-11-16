from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import numpy as np

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def basic_embeddings():
    # Single text
    text = "What is Machine Learning?"
    single_embedding = embeddings.embed_query(text)
    print(f"Vector Dimensions: {len(single_embedding)}")
    print(f"First 5 values: {single_embedding[:5]}")
    print(f"Vector norm: {np.linalg.norm(single_embedding):.4f}")

def batch_embeddings():
    text = [
        "What is Machine Learning?",
        "Explain the concept of overfitting in ML.",
        "How does a neural network work?",
    ]

    batch_embedding = embeddings.embed_documents(text)
    for i, emb in enumerate(batch_embedding):
        print(f"Text {i+1} - Vector Dimensions: {len(emb)}")
        print(f"Text {i+1} - First 5 values: {emb[:5]}")
        print(f"Text {i+1} - Vector norm: {np.linalg.norm(emb):.4f}")

def similarity_search():
    # Documents
    docs =  [
        "Python is a programming language",
        "JavaScript is used for web development",
        "Machine learning enables AI applications",
        "Deep learning uses neural networks",
        "Cats are popular pets",
    ]

    query = "What programming languages exist?"

    #embed docs and query
    doc_vector = embeddings.embed_documents(docs)
    query_vector = embeddings.embed_query(query)


    # Compute cosine similarity
    def cosine_similarity(vec1, vec2):
        return np.dot(vec1, vec2)/ (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    similarities = [cosine_similarity(query_vector, doc_vec) for doc_vec in doc_vector]

    # rank documents by similarity
    ranked_docs = sorted(zip(docs, similarities), key=lambda x: x[1], reverse=True)

    print(f"Query: {query}\n")
    print("===Ranked by similarity===")
    for doc, score in ranked_docs:
        print(f" {score:.4f}: {doc}")

def embedding_caching():
    from langchain_classic.embeddings.cache import CacheBackedEmbeddings
    from langchain_classic.storage import LocalFileStore
    import tempfile
    import time

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tempdir:
        store= LocalFileStore(root_path=tempdir)

        cached_embeddings = CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings=embeddings,
            document_embedding_cache=store,
            namespace="exercise",
        )

        text = "What is Reinforcement Learning?"

        #First call - computes the embedding
        start = time.perf_counter()
        print("First call (API):")
        vectors1 = cached_embeddings.embed_documents([text])
        print(f"Embedded {len(vectors1)} documents")
        print(f"First call took:{(time.perf_counter()- start)*1000:.2f} ms")

        # Second call: from cache
        start = time.perf_counter()
        print(f"\nSecond call (cache):")
        vectors2 = cached_embeddings.embed_documents([text])
        print(f"Embedded {len(vectors2)} documents")
        print(f"Second call took: {(time.perf_counter() - start) * 1000:.2f} ms")

        #Verify the same results 
        print(f"\nSame vectors: {np.allclose(vectors1[0], vectors2[0])}")

if __name__ == "__main__":
    # basic_embeddings()
    # batch_embeddings()
    # similarity_search()
    embedding_caching()