from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from dotenv import load_dotenv
load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Documents with both semantic content AND specific identifiers
documents = [
    Document(
        page_content='Product SKU-7742X is our flagship router. It supports '
                     'gigabit speeds and advanced QoS features.',
        metadata={'type': 'product'}
    ),
    Document(
        page_content='For network connectivity issues, first check the '
                     'ethernet cable and router status lights.',
        metadata={'type': 'troubleshooting'}
    ),
    Document(
        page_content='Error code E_CONN_REFUSED indicates the server '
                     'rejected the connection. Check firewall settings.',
        metadata={'type': 'error'}
    ),
    Document(
        page_content='The authentication process requires valid credentials. '
                     'Use OAuth2 for secure API access.',
        metadata={'type': 'auth'}
    ),
    Document(
        page_content='Router configuration guide: Access the admin panel '
                     'at 192.168.1.1 to modify settings.',
        metadata={'type': 'config'}
    ),
    Document(
        page_content='WCAG 2.1 compliance requires all images to have '
                     'alt text and sufficient color contrast.',
        metadata={'type': 'compliance'}
    ),
]

print(f'Loaded {len(documents)} documents')

vector_store = Chroma.from_documents(
    documents,
    embeddings,
    collection_name="hybrid_test",
)

vector_retriever = vector_store.as_retriever(
    search_kwargs={'k':3},#return top 3
)

print("vector retriever ready")

BM25_Retriever = BM25Retriever.from_documents(
    documents,
    k=3,
)
print("BM25 Retriever ready")

# combine with ensemble retriever
ensemble_retriever = EnsembleRetriever(
    retrievers=[BM25_Retriever, vector_retriever],
    weights=[0.5, 0.5], #Equal weight to both 
)
print("Hybrid retriever ready")

def test_query(query, name, retriever):
    '''test a query and show the results'''
    results = retriever.invoke(query)
    print(f"\n{name} - Query: '{query}'")
    for i, doc in enumerate(results[:3]):
        preview = doc.page_content[:80]
        print(f"{i+1}. {preview}")
    return results

# Test queries designed to challenge vector search
test_queries = [
    'SKU-7742X specifications',   # Exact product code
    'E_CONN_REFUSED error',       # Error code
    'How do I authenticate?',     # Semantic question
    'WCAG compliance',            # Acronym
    'router configuration',       # General semantic
]

for query in test_queries:
    print('='*60)

    # vector only
    vector_results = test_query(query, "VECTOR", vector_retriever)

    # BM25 only
    BM25_results = test_query(query, "BM25", BM25_Retriever)

    # Hybrid
    hybrid_results = test_query(query, "hybrid", ensemble_retriever)



# Hybrid retrieval using Reciprocal Rank Fusion (RRF)
# This is what EnsembleRetriever did internally
def hybrid_retrieve(query, retrievers, weights, k=3, rrf_k=60):
    """Combine multiple retrievers using weighted Reciprocal Rank Fusion."""
    doc_scores = {}  # page_content -> (score, doc)

    for retriever, weight in zip(retrievers, weights):
        results = retriever.invoke(query)
        for rank, doc in enumerate(results):
            key = doc.page_content
            rrf_score = weight * (1.0 / (rank + rrf_k))
            if key in doc_scores:
                doc_scores[key] = (doc_scores[key][0] + rrf_score, doc)
            else:
                doc_scores[key] = (rrf_score, doc)

    sorted_docs = sorted(doc_scores.values(), key=lambda x: x[0], reverse=True)