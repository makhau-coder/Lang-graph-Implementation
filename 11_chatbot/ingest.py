from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os
import httpx

load_dotenv()
os.environ["OPENAI_HTTP_CLIENT_VERIFY_SSL"] = "false"

# pdf_files = [
#     "jemh1a1.pdf"
# ]


pdf_files = [
    "jemh1a1.pdf",
    "jemh1a2.pdf",
    "jemh1an.pdf",
    "jemh1ps.pdf",
    "jemh101.pdf",
    "jemh102.pdf",
    "jemh103.pdf",
    "jemh104.pdf",
    "jemh105.pdf",
    "jemh106.pdf",
    "jemh107.pdf",
    "jemh108.pdf",
    "jemh109.pdf",
    "jemh110.pdf",
    "jemh111.pdf",
    "jemh112.pdf",
    "jemh113.pdf",
    "jemh114.pdf",
]

http_client = httpx.Client(verify=False)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=50
)

all_chunks = []

#C:\Users\abhay.chaudhary4\OneDrive - Pine Labs Limited\Coding\Rag_Practice\data

base_path = r"C:\Users\abhay.chaudhary4\OneDrive - Pine Labs Limited\Coding\Lang-Graph\11_chatbot\Ncert\Maths"

for pdf in pdf_files:
    file_path = os.path.join(base_path, pdf)
    
    if not os.path.exists(file_path):
        print(f"Error: Could not find file at {file_path}")
        continue # Skip this file and move to the next one
        
    print(f"Loading: {file_path}")
    
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    chunks = splitter.split_documents(docs)
    
    for chunk in chunks:
        chunk.metadata["source"] = pdf
        
    all_chunks.extend(chunks)

embedding = AzureOpenAIEmbeddings(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    http_client=http_client
)


if os.path.exists("11_chatbot/DB/Maths"):
    vectordb = Chroma(
        persist_directory="11_chatbot/DB/Maths",
        embedding_function=embedding
    )
    vectordb.add_documents(all_chunks)

else:
    vectordb = Chroma.from_documents(
        documents=all_chunks,
        embedding=embedding,
        persist_directory="11_chatbot/DB/Maths"
    )

vectordb.persist()

print("done")