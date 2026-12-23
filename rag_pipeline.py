
import hashlib
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from llm import embeddings


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PDF_FOLDER = BASE_DIR / "data" / "central_policies"
CHROMA_FOLDER = BASE_DIR / "chroma_db"

COLLECTION_NAME = "central_government_policies"

BATCH_SIZE = 50
WAIT_SECONDS = 65


# ==========================================
# 2. LOAD PDF DOCUMENTS
# ==========================================

def load_policy_documents():

    documents = []

    pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {PDF_FOLDER}"
        )

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_file in pdf_files:

        print(f"\nLoading: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))

        pdf_documents = loader.load()

        for doc in pdf_documents:
            doc.metadata["source"] = pdf_file.name

        documents.extend(pdf_documents)

        print(f"Pages loaded: {len(pdf_documents)}")

    print(f"\nTotal pages loaded: {len(documents)}")

    return documents


# ==========================================
# 3. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    print(f"\nTotal chunks created: {len(chunks)}")

    return chunks


# ==========================================
# 4. GENERATE STABLE CHUNK ID
# ==========================================

def get_chunk_id(chunk):

    source = chunk.metadata.get("source", "Unknown")
    page = chunk.metadata.get("page", "")

    unique_text = f"{source}|{page}|{chunk.page_content}"

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


# ==========================================
# 5. CONNECT TO EXISTING CHROMADB
# ==========================================

def create_vector_store(chunks):

    if not chunks:
        raise ValueError("No chunks available.")

    print("\nConnecting to existing ChromaDB...")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_FOLDER)
    )

    collection = vector_store._collection

    initial_count = collection.count()

    print("\nExisting ChromaDB records:", initial_count)

    # Read existing records without generating embeddings
    existing_data = collection.get(
        include=["documents", "metadatas"]
    )

    existing_fingerprints = set()

    for document, metadata in zip(
        existing_data["documents"],
        existing_data["metadatas"]
    ):

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "")

        unique_text = f"{source}|{page}|{document}"

        fingerprint = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        existing_fingerprints.add(fingerprint)

    # ======================================
    # 6. IDENTIFY MISSING CHUNKS
    # ======================================

    missing_chunks = []
    missing_ids = []

    for chunk in chunks:

        fingerprint = get_chunk_id(chunk)

        if fingerprint not in existing_fingerprints:

            missing_chunks.append(chunk)
            missing_ids.append(fingerprint)

            # Avoid duplicate chunks in this run
            existing_fingerprints.add(fingerprint)

    print("\n========== INDEXING SUMMARY ==========")

    print("Expected chunks:", len(chunks))
    print("Existing records:", initial_count)
    print("Already indexed:", len(chunks) - len(missing_chunks))
    print("Missing chunks:", len(missing_chunks))

    if not missing_chunks:

        print("\nAll chunks are already indexed.")

        return vector_store

    # ======================================
    # 7. INDEX ONLY MISSING CHUNKS
    # ======================================

    total_missing = len(missing_chunks)

    total_batches = (
        total_missing + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print("\nStarting resumable indexing...")

    print("Batch size:", BATCH_SIZE)
    print("Total batches:", total_batches)
    print("Wait between batches:", WAIT_SECONDS, "seconds")

    for start in range(0, total_missing, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_missing)

        batch_number = (start // BATCH_SIZE) + 1

        batch_chunks = missing_chunks[start:end]
        batch_ids = missing_ids[start:end]

        print("\n-------------------------------------")
        print(f"Processing batch {batch_number}/{total_batches}")
        print(f"Chunks: {start + 1} to {end}")
        print("-------------------------------------")

        # Generate embeddings and save to ChromaDB
        vector_store.add_documents(
            documents=batch_chunks,
            ids=batch_ids
        )

        stored_count = collection.count()

        print("Batch saved successfully.")
        print("Current ChromaDB records:", stored_count)

        # Wait between batches to manage API usage
        if batch_number < total_batches:

            print(
                f"Waiting {WAIT_SECONDS} seconds "
                "before the next batch..."
            )

            time.sleep(WAIT_SECONDS)

    # ======================================
    # 8. FINAL VERIFICATION
    # ======================================

    final_count = collection.count()

    print("\n========== INDEXING COMPLETED ==========")

    print("Initial records:", initial_count)
    print("Final records:", final_count)
    print("New records added:", final_count - initial_count)

    print("\nExpected total chunks:", len(chunks))

    if final_count >= len(chunks):

        print("\nAll expected chunks are stored.")

    else:

        print("\nSome chunks may still be missing.")

        print(
            "Run this script again to identify "
            "and process any remaining chunks."
        )

    return vector_store


# ==========================================
# 9. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\n=====================================")
    print("POLICYRESEARCH AI - RAG PIPELINE")
    print("=====================================")

    documents = load_policy_documents()

    chunks = split_documents(documents)

    vector_store = create_vector_store(chunks)

    print("\nRAG pipeline execution completed!")
