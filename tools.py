
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

# Load API keys from .env
load_dotenv()

from llm import embeddings


# ==========================================
# 1. ChromaDB Configuration
# ==========================================

CHROMA_FOLDER = "chroma_db"
COLLECTION_NAME = "central_government_policies"


# Connect to existing vector database
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_FOLDER
)


# ==========================================
# 2. Diagnostic Checks
# ==========================================

def check_chromadb():

    print("\n========== CHROMADB DIAGNOSTICS ==========")

    print("Collection name:", vector_store._collection.name)

    total_documents = vector_store._collection.count()

    print("Total stored chunks:", total_documents)

    if total_documents == 0:
        print("WARNING: ChromaDB collection is empty!")
        return

    # Retrieve metadata from ALL stored chunks
    data = vector_store._collection.get(
        include=["metadatas"]
    )

    filenames = {}

    for metadata in data["metadatas"]:

        source = metadata.get("source", "Unknown")

        filenames[source] = filenames.get(source, 0) + 1

    print("\nStored PDF filenames and chunk counts:")

    for filename, count in sorted(filenames.items()):

        print(f"{filename}: {count} chunks")

    print("\nChecking PM-KISAN document:")

    pm_kisan = filenames.get(
        "PM_KISAN_Operational_Guidelines.pdf", 0
    )

    print("PM-KISAN chunks:", pm_kisan)

    if pm_kisan == 0:
        print("PM-KISAN PDF is NOT present in the current collection.")
    else:
        print("PM-KISAN PDF is present in the current collection.")

    print("==========================================\n")


# ==========================================
# 3. Policy Document Mapping
# ==========================================

POLICY_DOCUMENTS = {

    "pm-kisan": ["PM_KISAN_Operational_Guidelines.pdf"],

    "pm kisan": ["PM_KISAN_Operational_Guidelines.pdf"],

    "startup india": [
        "Startup_India-Way_Ahead.pdf",
        "Startup_India_Action_Plan_2016.pdf",
        "Startup_India_Revised_Recognition_Notification_2026.pdf"
    ],

    "education": [
        "National_Education_Policy_2020.pdf"
    ],

    "national education policy": [
        "National_Education_Policy_2020.pdf"
    ],

    "health": [
        "National Health Policy 2017 (English).pdf"
    ],

    "health policy": [
        "National Health Policy 2017 (English).pdf"
    ],

    "mission shakti": [
        "Mission_Shakti_Guidelines_2022.pdf"
    ],

    "electricity": [
        "Draft_National_Electricity_Policy_2026.pdf"
    ],

    "electricity policy": [
        "Draft_National_Electricity_Policy_2026.pdf"
    ],

    "pmay": [
        "PMAY_Urban_2_Operational_Guidelines_2024.pdf"
    ],

    "pmay urban": [
        "PMAY_Urban_2_Operational_Guidelines_2024.pdf"
    ],

    "skill development": [
        "National_Policy_Skill_Development_Entrepreneurship_2015.pdf",
        "Reimagining-Skilling-for-Viksit-Bharat-2047.pdf"
    ],

    "entrepreneurship": [
        "National_Policy_Skill_Development_Entrepreneurship_2015.pdf"
    ],

    "india ndc": [
        "India_Nationally_Determined_Contribution_2031_2035.pdf"
    ]
}


# ==========================================
# 4. Identify Policy Documents
# ==========================================

def identify_policy_documents(query: str):

    query_lower = query.lower()

    matched_documents = []

    for keyword, filenames in POLICY_DOCUMENTS.items():

        if keyword in query_lower:

            for filename in filenames:

                if filename not in matched_documents:
                    matched_documents.append(filename)

    return matched_documents


# ==========================================
# 5. Policy Search Tool (RAG)
# ==========================================

@tool
def search_policy_documents(query: str) -> str:
    """
    Search Central Government policy documents.

    Identify relevant policy documents and retrieve
    information about objectives, eligibility, benefits
    and provisions.
    """

    matched_documents = identify_policy_documents(query)

    print("\nMatched policy documents:", matched_documents)

    # Search identified policy documents
    if matched_documents:

        results = vector_store.similarity_search_with_score(
            query,
            k=5,
            filter={
                "source": {"$in": matched_documents}
            }
        )

    else:

        # Search all policy documents
        results = vector_store.similarity_search_with_score(
            query,
            k=5
        )

    if not results:

        return "No relevant information found in the policy documents."

    response = []

    for document, score in results:

        source = document.metadata.get(
            "source", "Unknown document"
        )

        page = document.metadata.get(
            "page", "Unknown"
        )

        if isinstance(page, int):
            page += 1

        result_text = f"""
Source: {source}
Page: {page}
Distance Score (lower is better): {score:.4f}

Content:
{document.page_content}
"""

        response.append(result_text)

    return "\n\n------------------------------\n\n".join(response)


# ==========================================
# 6. Tavily Web Search Configuration
# ==========================================

tavily_search = TavilySearch(
    max_results=5,
    topic="general"
)


# ==========================================
# 7. Web Search Tool
# ==========================================

@tool
def web_search(query: str) -> str:
    """
    Search the internet for Central Government policies,
    schemes and other information not sufficiently
    available in the uploaded policy documents.
    """

    print("\nWeb Search Tool: Searching the internet...")

    results = tavily_search.invoke({
        "query": query
    })

    formatted_results = []

    # Include the direct answer if Tavily provides one
    answer = results.get("answer")

    if answer:
        formatted_results.append(
            f"Search Summary:\n{answer}"
        )

    # Format individual search results
    for item in results.get("results", []):

        formatted_results.append(
            f"""
Title: {item.get('title', 'Unknown')}

URL: {item.get('url', 'Unknown')}

Content:
{item.get('content', 'No content available')}
"""
        )

    if not formatted_results:
        return "No relevant web search results found."

    return "\n\n------------------------------\n\n".join(
        formatted_results
    )


# ==========================================
# 8. Test Retrieval and Web Search
# ==========================================

if __name__ == "__main__":

    # Check ChromaDB
    check_chromadb()

    # Test PDF retrieval
    test_queries = [
        "What are the objectives of the PM-KISAN scheme?",
        "What are the objectives of National Education Policy 2020?",
        "What are the objectives of Mission Shakti?",
        "What are the benefits provided under PMAY Urban 2.0?",
        "What are the objectives of Startup India?"
    ]

    for query in test_queries:

        print("\n" + "=" * 70)
        print("QUESTION:", query)
        print("=" * 70)

        result = search_policy_documents.invoke(
            {"query": query}
        )

        print(result)

    # Test Tavily Web Search independently
    print("\n" + "=" * 70)
    print("TESTING TAVILY WEB SEARCH")
    print("=" * 70)

    web_result = web_search.invoke({
        "query": "Latest Central Government schemes in India"
    })

    print(web_result)
