import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space":"cosine"}
)

query= "How does Netflix uses WAL?"

retriever = db.as_retriever(search_kwargs={"k":5})

relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")

print("---Context---")
for i, doc in enumerate(relevant_docs,1):
    print(f"Document [i]:\n{doc.page_content}\n")

combined_input = f"""Based on the following documents,please answer the question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Please Provide a clear,helpful answer using only the information from the documents. If you can't find the answer in the document say "I don't have enough information to answer the question based on the provided documents".
"""

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    print(
        "\n---Generated Response---\n"
        "Skipping Groq generation because `GROQ_API_KEY` is not set "
        "(set it in `.env` or your environment). Retrieval context is still printed above."
    )
    raise SystemExit(0)

model = ChatGroq(model="openai/gpt-oss-20b",temperature=0.9)

messages = [
    SystemMessage(content="You are a helpful assistant that can answer questions based on the provided documents."),
    HumanMessage(content=combined_input),
]

result = model.invoke(messages)

print(f"\n---Generated Response---")
print("Content only:")
print(result.content)