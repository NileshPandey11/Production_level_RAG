import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader

from dotenv import load_dotenv
load_dotenv()

def load_text_file():
    """Create a temporary text file and load it with TextLoader.  """
    # Create a temporary .txt file just for this demo
    with tempfile.NamedTemporaryFile(
        mode = "w", suffix = ".txt", delete = False, encoding = "utf-8"
    ) as f:
        f.write("This file is used to demonstrate the Text loader.")
        temp_path = f.name
    # Create the loader and load the file into Document objects
    loader = TextLoader(temp_path, encoding = "utf-8")
    docs = loader.load()

    print(f"Loaded {len(docs)} document(s)")
    print ("Content Preview:", docs[0].page_content[:100] )
    print("Metadata:", docs[0].metadata)
    return docs

def pdf_loader(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} document(s) from PDF")
    for i, doc in enumerate(documents):
        print(f"\nDocument {i+1} preview:", doc.page_content[:100])
        print("metadata:", doc.metadata)
    return documents

if __name__ == "__main__":
    load_text_file()
    pdf_loader("docs/langchain_demo.pdf")