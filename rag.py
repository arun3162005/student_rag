from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama


# Create embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# Load Chroma vector database
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# Create LLM
llm = ChatOllama(
    model="gemma3:1b",
    temperature=0
)


print("RAG chatbot ready!")
print("Type 'exit' to stop.\n")


# Chat loop
while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    # Retrieve relevant documents
    documents = retriever.invoke(question)

    # Combine retrieved documents
    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    # Create prompt
    prompt = f"""
You are a helpful RAG assistant.

Answer the question using ONLY the context below.

If the answer is not available in the context,
say "The information is not available in the documents."

Context:

{context}

Question:

{question}

Answer:
"""

    # Get response from LLM
    response = llm.invoke(prompt)

    print("\nAssistant:", response.content)
    print("\n" + "-" * 60)