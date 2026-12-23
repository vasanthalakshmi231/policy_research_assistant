
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from urllib.parse import urlparse

load_dotenv()

from llm import embeddings


# 1. CHROMADB CONNECTION

vector_store = Chroma(
    collection_name="central_government_policies",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)


# 2. POLICY DOCUMENT MAPPING

POLICY_DOCUMENTS = {
    "pm-kisan": ["PM_KISAN_Operational_Guidelines.pdf"],
    "pm kisan": ["PM_KISAN_Operational_Guidelines.pdf"],

    "startup india": [
        "Startup_India-Way_Ahead.pdf",
        "Startup_India_Action_Plan_2016.pdf",
        "Startup_India_Revised_Recognition_Notification_2026.pdf"
    ],

    "education": ["National_Education_Policy_2020.pdf"],
    "health": ["National Health Policy 2017 (English).pdf"],
    "mission shakti": ["Mission_Shakti_Guidelines_2022.pdf"],

    "electricity": ["Draft_National_Electricity_Policy_2026.pdf"],

    "pmay": ["PMAY_Urban_2_Operational_Guidelines_2024.pdf"],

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


# 3. IDENTIFY DOCUMENTS

def identify_policy_documents(query):

    query = query.lower()

    return list(dict.fromkeys(
        filename
        for keyword, filenames in POLICY_DOCUMENTS.items()
        if keyword in query
        for filename in filenames
    ))


# 4. RAG SEARCH TOOL

@tool
def search_policy_documents(query: str) -> str:
    """Search Central Government policy PDFs using ChromaDB."""

    matched_documents = identify_policy_documents(query)

    print("\nMatched policy documents:", matched_documents)

    search_args = {"k": 5}

    if matched_documents:
        search_args["filter"] = {
            "source": {"$in": matched_documents}
        }

    results = vector_store.similarity_search_with_score(
        query, **search_args
    )

    if not results:
        return "No relevant information found in policy documents."

    return "\n\n".join(
        f"""
Source: {doc.metadata.get('source', 'Unknown')}
Page: {doc.metadata.get('page', 'Unknown') + 1 if isinstance(doc.metadata.get('page'), int) else 'Unknown'}
Content:
{doc.page_content}
"""
        for doc, score in results
    )


# 5. OFFICIAL WEB SEARCH

OFFICIAL_DOMAINS = [
    "pmindia.gov.in",
    "pib.gov.in",
    "india.gov.in",
    "indiabudget.gov.in",
    "cabsec.gov.in",
    "agricoop.gov.in",
    "education.gov.in",
    "mohua.gov.in"
]

tavily_search = TavilySearch(
    max_results=10,
    topic="general"
)


def is_official_source(url):

    domain = urlparse(url).hostname or ""

    return any(
        domain.lower() == official
        or domain.lower().endswith("." + official)
        for official in OFFICIAL_DOMAINS
    )


# 6. WEB SEARCH TOOL

@tool
def web_search(query: str) -> str:
    """Search official Government of India websites."""

    print("\nWeb Search Tool: Searching official websites...")

    try:
        results = tavily_search.invoke({
            "query": query,
            "include_domains": OFFICIAL_DOMAINS
        })

        return "\n\n".join(
            f"Title: {item.get('title')}\n"
            f"URL: {item.get('url')}\n"
            f"Content: {item.get('content')}"
            for item in results.get("results", [])
            if is_official_source(item.get("url", ""))
        ) or "No relevant official government sources found."

    except Exception as e:
        return f"Web search failed: {e}"


# 7. TEST

if __name__ == "__main__":

    print("Total ChromaDB chunks:", vector_store._collection.count())

    result = search_policy_documents.invoke({
        "query": "What are the objectives of PM-KISAN?"
    })

    print(result)
