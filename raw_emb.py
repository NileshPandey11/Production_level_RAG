import os
from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

# conversation = client.chat.completions.create(
#     model="openai/gpt-oss-20b",
#     messages=[
#         {"role":"system", "content":"You are a helpful assistant."},
#         {"role":"user", "content":"What is the capital of France?"},
#     ],
# )
# print(conversation.choices[0].message.content)

from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
response = model.encode("Your text string goes here")
print(response)
print(len(response))