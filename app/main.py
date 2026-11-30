from fastapi import FastAPI
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from contextlib import asynccontextmanager
import chromadb

load_dotenv()


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT = ChatPromptTemplate.from_template("""
Answer the question using ONLY the context below. If the answer isn't in the context, say "I don't know."

Context:
{context}

Question: {question}
""")

llm=None
retriever=None

@asynccontextmanager
async def lifespan(app:FastAPI):


    print("Loading RAG service")
    global llm,retriever

    embedding_env = os.getenv("EMBEDDING_ENV").lower()
    chroma_client = chromadb.HttpClient(host="localhost", port=8001)
    coll_name=None

    if(embedding_env.lower() == "local"):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"local_files_only": True},
        )

        coll_name="rag_docs_local"
    else:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",  
            output_dimensionality=768,     
        )

        coll_name="rag_docs_cloud"

    
    vector_store = Chroma(
        client=chroma_client,
        collection_name=coll_name,
        embedding_function=embeddings,
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    print("RAG service ready.")

    yield

    print("Shutdown RAG service")



app = FastAPI(title="RAG pipeline",lifespan=lifespan)

@app.post("/ask")
def ask(question:str):
   
    retrieved_docs = retriever.invoke(question)

    context = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)

    messages = PROMPT.format_messages(context=context, question=question)
    response = llm.invoke(messages)

    return (response.text)
