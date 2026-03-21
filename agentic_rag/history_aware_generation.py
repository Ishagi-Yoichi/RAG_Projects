from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

#Connecting to Document Store
persistent_directory = "db/chroma_db"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space":"cosine"}
)

model = ChatGroq(model="openai/gpt-oss-20b",temperature=0.9)

#Store our conversations as msgs
chat_history =[]

def ask_question(user_question):
    print(f"\n --You asked: {user_question} --")

    #make question clear using chat history
    if chat_history:
        #ask ai to make question standalone
        messages=[
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}"),
        ]

        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Searching for: {search_question}")
    
    else:
        search_question=user_question

    #find relevant docs
    retriever = db.as_retriever(search_kwargs={"k":3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs,1):
        #show first 2 lines of each docs
        lines = doc.page_content.split('\n')[:2]
        preview = '\n'.join(lines)
        print(f" Doc {i}: {preview}...")
    
    #coreate final input
    combined_input = f""""Based on the following documents, please answer this question: {user_question}
    
    Documents:
    {"\n".join([f"- {doc.page_content}" for doc in docs])}
    
    Please Provide a clear,helpful answer using only the information from the documents. If you can't find the answer in the document say "I don't have enough information to answer the question based on the provided documents".
    """
    #get the answer
    messages= [
        SystemMessage(content="You are a helpful assistant that answers the questions based on provided documents and conversations history."),
    ] + chat_history + [
        HumanMessage(content=combined_input),
    ]
    result = model.invoke(messages)
    answer = result.content

    #remember this conversation
  
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"\nAnswer: {answer}")
    return answer

def start_chat():
    print("\nWelcome to the Chatbot, Ask me questions! Type 'exit' to end the conversation.")

    while True:
        question = input("\n Your questions: ")

        if question.lower() == 'quit':
            print("GoodBye!")
            break

        ask_question(question)


if __name__ == "__main__":
    start_chat()