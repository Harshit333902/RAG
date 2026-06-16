from langchain_community.document_loaders import TextLoader
import glob
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os
import shutil
import time

# Load environment variables. Assumes that project contains .env file with API keys
load_dotenv()

CHROMA_PATH = "chroma"
DATA_PATH = "data/books"


def main():
    generate_data_store()


def generate_data_store():
    documents = load_documents()
    chunks = split_text(documents)
    save_to_chroma(chunks)


def load_documents():
    documents = []
    for filepath in glob.glob(os.path.join(DATA_PATH, "*.md")):
        loader = TextLoader(filepath, encoding="utf-8")
        documents.extend(loader.load())
    return documents


def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

    if len(chunks) > 10:
        document = chunks[10]
        print(document.page_content)
        print(document.metadata)

    return chunks


def save_to_chroma(chunks: list[Document]):
    # Clear out the database first.
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embedding_function = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # Process in small batches to stay within Gemini free tier rate limit (100 req/min)
    BATCH_SIZE = 50
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

    def embed_with_retry(func, *args, max_retries=3, **kwargs):
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    wait = 60 * (attempt + 1)
                    print(f"  Rate limited. Waiting {wait}s before retry {attempt+1}/{max_retries}...")
                    time.sleep(wait)
                else:
                    raise
        raise Exception("Max retries exceeded")

    # Create DB with first batch
    first_batch = chunks[:BATCH_SIZE]
    print(f"Processing batch 1/{total_batches} ({len(first_batch)} chunks)...")
    db = embed_with_retry(Chroma.from_documents, first_batch, embedding_function, persist_directory=CHROMA_PATH)

    # Add remaining batches with delay
    for i in range(BATCH_SIZE, len(chunks), BATCH_SIZE):
        batch_num = (i // BATCH_SIZE) + 1
        batch = chunks[i:i + BATCH_SIZE]
        print(f"Waiting 65s for rate limit reset...")
        time.sleep(65)
        print(f"Processing batch {batch_num}/{total_batches} ({len(batch)} chunks)...")
        embed_with_retry(db.add_documents, batch)

    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")


if __name__ == "__main__":
    main()
