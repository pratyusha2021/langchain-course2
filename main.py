
import os
from dotenv import load_dotenv

from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

if __name__ == "__main__":

    # 1. Load document
    loader = UnstructuredLoader(
        file_path="alia.txt",
        chunking_strategy="basic",
        max_characters=1000000,
    )

    documents = loader.load()

    # 2. Split documents
    print("Splitting...")

    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    texts = text_splitter.split_documents(documents)

    print("Number of chunks:", len(texts))

    # 3. Create embeddings
    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    # 4. Store in Pinecone
    print("Ingesting...")

    vectorstore = PineconeVectorStore.from_documents(
        texts,
        embeddings,
        index_name=os.environ["INDEX_NAME"],
    )

    print("Ingestion completed!")

    # 5. Create retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # 6. Load Ollama chat model
    llm = ChatOllama(
        model="qwen3:1.7b",
        temperature=0
    )

    # 7. Create prompt template
    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the following context.

    If the answer is not available in the context,
    say that you don't know.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    # 8. Ask questions
    while True:

        question = input("\nAsk a question (type exit to quit): ")

        if question.lower() == "exit":
            break

        # Retrieve relevant documents
        print("\nRetrieving relevant documents...")

        retrieved_docs = retriever.invoke(question)

        # Combine retrieved chunks
        context = "\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )

        # Generate prompt
        final_prompt = prompt.invoke({
            "context": context,
            "question": question
        })

        # Generate answer
        print("\nGenerating answer...")

        response = llm.invoke(final_prompt)

        print("\nAnswer:")
        print(response.content)

        # Show source documents
        # print("\nSources:")
        # for doc in retrieved_docs:
        #     print(doc.metadata)
