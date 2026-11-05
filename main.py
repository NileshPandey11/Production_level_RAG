from dotenv import load_dotenv
load_dotenv()

from importlib import metadata
print("langchain-core version:", metadata.version("langchain-core"))
print("langgraph version:", metadata.version("langgraph"))

import os
from langchain_openai import ChatOpenAI


def main():
    print("Hello from lang-course!")
    llm = ChatOpenAI(
        model = "openai/gpt-oss-20b",
        api_key = os.getenv("GROQ_API_KEY"),
        base_url = "https://api.groq.com/openai/v1",
        temperature = 0
    )
    response = llm.invoke("Say setup complete in one word")
    print(response.content)
if __name__ == "__main__":
    main()
