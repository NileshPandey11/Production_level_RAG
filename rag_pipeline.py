#=====STEP-1 IMPORTS=====
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()

embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)
# print("setup ok")

#=====STEP-2 KNOWLEDGE BASE AND CHUNKS=====
KNOWLEDGE_BASE="""# Langchain Framework

Langchain is a framework for developing applications powered by language models. It was created by Harrison Chase in October 2022.

## Langgraph

Langgraph is a library for building stateful, multi-actor applications.

## Pricing

Langchain is open source and free. LangSmith has a free tier and paid plans starting at $39/month.
"""

def create_kb():
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)

    doc = Document(
        page_content=KNOWLEDGE_BASE,
        metadata={"source":"langchain_kb.md"},
    )

    chunks = splitter.split_documents([doc])

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
    )
    return vector_store

#=====STEP-3 RAG CHAIN=====
def demo_basic_rag():
    vector_store = create_kb()
    retriever = vector_store.as_retriever(search_kwargs={"k":2})

    prompt = ChatPromptTemplate.from_template(
        """Answer the question based only on the following context:

{context}

Question: {question}

Answer concisely, if you don't know, say "I don't know."
"""
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = rag_chain.invoke("Who created Langchain?")
    print(answer)


def demo_rag_with_sources():
    vector_store = create_kb()
    retriever = vector_store.as_retriever(search_kwargs={"k":3})

    prompt = ChatPromptTemplate.from_template(
        """Answer the question based on the context below. Mention which sources you used.

Context:
{context}

Question: {question}

Answer (include sources):"""
    )

    def format_docs_with_sources(docs):
        formatted = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "unknown")
            formatted.append(f"[{i+1}] {source}: \n{doc.page_content}")
        return "\n\n".join(formatted)

    rag_chain = (
        {"context": retriever | format_docs_with_sources, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    answer = rag_chain.invoke("What is the pricing details?")
    print(answer)

#=====STEP-5 RAG WITH FALLBACK=====
def demo_rag_with_fallback():
    vector_store = create_kb()
    retriever = vector_store.as_retriever(search_kwargs={"k":2})

    prompt = ChatPromptTemplate.from_template(
        """Answer the question based ONLY on the following context.
if the answer is not in the context, respond with exactly: "I don't have information about that in my knowledge base."

Context:
{context}

Question: {question}

Answer:
"""
    )
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    questions = [
        "What is the pricing of LangSmith?",
        "What is the stock price of OpenAI?",
        "How do I deploy Langchain to AWS?",
    ]

    for q in questions:
        print(f"Q: {q}")
        print(f"A: {rag_chain.invoke(q)}\n")


if __name__ == "__main__":
    #demo_basic_rag()
    #demo_rag_with_sources()
    demo_rag_with_fallback()