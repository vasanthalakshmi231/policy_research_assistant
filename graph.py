
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from llm import llm
from tools import search_policy_documents, web_search


# 1. STATE

class PolicyResearchState(TypedDict):
    question: str
    retrieved_information: str
    web_information: str
    retrieval_status: str
    analysis: str
    verification: str
    final_answer: str


# 2. HELPER

def get_text(response):
    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    return str(content)


# 3. RESEARCH AGENT

def research_agent(state):
    print("\nResearch Agent: Searching PDFs...")

    result = search_policy_documents.invoke({
        "query": state["question"]
    })

    return {"retrieved_information": str(result)}


# 4. SUFFICIENCY CHECK

def sufficiency_check_agent(state):
    print("\nChecking PDF information...")

    pdf_info = state["retrieved_information"]

    if (
        not pdf_info.strip()
        or "NO_MATCHING_POLICY_DOCUMENTS" in pdf_info
        or "NO_RELEVANT_INFORMATION" in pdf_info
        or "No relevant information found" in pdf_info
    ):
        print("PDF Status: INSUFFICIENT")
        return {"retrieval_status": "INSUFFICIENT"}

    prompt = f"""
    Decide whether the PDF evidence directly answers the question.

    Question:
    {state['question']}

    PDF Evidence:
    {pdf_info}

    Rules:
    - Check relevance and completeness.
    - Unrelated information is insufficient.
    - If the question asks for latest information,
      old documents alone are insufficient.
    - Do not guess.

    Return only SUFFICIENT or INSUFFICIENT.
    """

    response = llm.invoke(prompt)
    result = get_text(response).strip().upper()

    status = (
        "SUFFICIENT"
        if result.startswith("SUFFICIENT")
        and not result.startswith("INSUFFICIENT")
        else "INSUFFICIENT"
    )

    print("PDF Status:", status)

    return {"retrieval_status": status}


# 5. ROUTER

def route_research(state):
    if state["retrieval_status"] == "SUFFICIENT":
        return "analysis_agent"

    return "web_research_agent"


# 6. WEB RESEARCH AGENT

def web_research_agent(state):
    print("\nWeb Research Agent: Searching web...")

    result = web_search.invoke({
        "query": (
            state["question"]
            + " Prefer official Government of India sources."
        )
    })

    return {"web_information": str(result)}


# 7. ANALYSIS AGENT

def analysis_agent(state):
    print("\nAnalysis Agent: Analysing information...")

    prompt = f"""
    You are a Central Government Policy Research Analyst.

    Question:
    {state['question']}

    PDF Evidence:
    {state['retrieved_information']}

    Web Evidence:
    {state['web_information']}

    Prepare an accurate answer using the evidence.

    Rules:
    1. Use evidence-supported facts only.
    2. Prefer official Government of India sources.
    3. Include PDF filenames and page numbers.
    4. Include web URLs when available.
    5. Exclude State Government schemes.
    6. Distinguish new schemes from existing schemes.
    7. Distinguish draft policies from finalized policies.
    8. Never invent dates, benefits or figures.
    9. Mention missing information.
    10. Do not claim comprehensive coverage without evidence.

    Include:
    - Overview
    - Main Findings
    - Relevant Schemes or Policies
    - Source References
    - Limitations
    """

    response = llm.invoke(prompt)

    return {"analysis": get_text(response)}


# 8. VERIFICATION AGENT

def verification_agent(state):
    print("\nVerification Agent: Checking answer...")

    prompt = f"""
    Verify the answer using the available evidence.

    Question:
    {state['question']}

    PDF Evidence:
    {state['retrieved_information']}

    Web Evidence:
    {state['web_information']}

    Generated Answer:
    {state['analysis']}

    Check factual claims, dates, figures and references.
    Do not mark unsupported claims as verified.

    Return VERIFIED if important claims are supported.
    Otherwise return NEEDS_REVISION.
    Briefly explain your decision.
    """

    response = llm.invoke(prompt)
    verification = get_text(response).strip()

    final_answer = (
        state["analysis"]
        + "\n\n---\n\n### Verification Report\n\n"
        + verification
    )

    print("Verification:", verification)

    return {
        "verification": verification,
        "final_answer": final_answer
    }


# 9. BUILD GRAPH

workflow = StateGraph(PolicyResearchState)

workflow.add_node("research_agent", research_agent)
workflow.add_node("sufficiency_check_agent", sufficiency_check_agent)
workflow.add_node("web_research_agent", web_research_agent)
workflow.add_node("analysis_agent", analysis_agent)
workflow.add_node("verification_agent", verification_agent)

workflow.add_edge(START, "research_agent")
workflow.add_edge("research_agent", "sufficiency_check_agent")

workflow.add_conditional_edges(
    "sufficiency_check_agent",
    route_research,
    {
        "analysis_agent": "analysis_agent",
        "web_research_agent": "web_research_agent"
    }
)

workflow.add_edge("web_research_agent", "analysis_agent")
workflow.add_edge("analysis_agent", "verification_agent")
workflow.add_edge("verification_agent", END)

policy_research_graph = workflow.compile()


# 10. TEST

if __name__ == "__main__":

    question = (
        "What are the major new Central Government schemes "
        "introduced in India during 2026?"
    )

    print("\nQuestion:", question)

    result = policy_research_graph.invoke({
        "question": question,
        "retrieved_information": "",
        "web_information": "",
        "retrieval_status": "",
        "analysis": "",
        "verification": "",
        "final_answer": ""
    })

    print("\n========== POLICY RESEARCH AI ==========\n")
    print(result["final_answer"])
