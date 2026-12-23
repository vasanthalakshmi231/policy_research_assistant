
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from llm import llm
from tools import search_policy_documents, web_search


# =====================================
# 1. STATE
# =====================================

class PolicyResearchState(TypedDict):
    question: str
    retrieved_information: str
    web_information: str
    retrieval_status: str
    analysis: str
    verification: str
    verification_status: str
    revision_count: int
    final_answer: str


# =====================================
# 2. HELPER FUNCTION
# =====================================

def get_text(response):
    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            item.get("text", "") if isinstance(item, dict)
            else str(item)
            for item in content
        )

    return str(content)


# =====================================
# 3. RESEARCH AGENT
# =====================================

def research_agent(state):

    print("\nResearch Agent: Searching PDF documents...")

    result = search_policy_documents.invoke({
        "query": state["question"]
    })

    return {
        "retrieved_information": str(result)
    }


# =====================================
# 4. SUFFICIENCY CHECK AGENT
# =====================================

def sufficiency_check_agent(state):

    print("\nSufficiency Agent: Checking PDF information...")

    prompt = f"""
    Question: {state['question']}

    Retrieved PDF information:
    {state['retrieved_information']}

    Is the PDF information sufficient to answer the
    complete question?

    Rules:
    1. Return INSUFFICIENT if important information is missing.
    2. For latest, current, recent or newly launched
       information, old PDFs are not sufficient.
    3. Return SUFFICIENT only when the PDF evidence
       directly answers the question.

    Return only SUFFICIENT or INSUFFICIENT.
    """

    response = llm.invoke(prompt)
    result = get_text(response).strip().upper()

    status = (
        "SUFFICIENT"
        if result.startswith("SUFFICIENT")
        else "INSUFFICIENT"
    )

    print("PDF Status:", status)

    return {"retrieval_status": status}


# =====================================
# 5. RESEARCH ROUTER
# =====================================

def route_research(state):

    if state["retrieval_status"] == "SUFFICIENT":
        return "analysis_agent"

    return "web_research_agent"


# =====================================
# 6. WEB RESEARCH AGENT
# =====================================

def web_research_agent(state):

    print("\nWeb Research Agent: Searching the web...")

    result = web_search.invoke({
        "query": (
            state["question"]
            + " Prefer official Government of India sources."
        )
    })

    return {
        "web_information": str(result)
    }


# =====================================
# 7. ANALYSIS AGENT
# =====================================

def analysis_agent(state):

    print("\nAnalysis Agent: Analysing information...")

    prompt = f"""
    You are a Central Government Policy Research Analyst.

    User Question:
    {state['question']}

    PDF Information:
    {state['retrieved_information']}

    Web Information:
    {state['web_information']}

    Prepare an accurate answer using the available evidence.

    Rules:
    1. Use only evidence-supported information.
    2. Prefer official Government of India sources.
    3. Include PDF filenames and page numbers.
    4. Include web source URLs when available.
    5. Exclude State Government policies and schemes.
    6. Distinguish draft and finalized policies.
    7. For newly launched schemes, include only schemes
       with evidence of a launch in the requested period.
    8. Keep existing active schemes separate from new ones.
    9. Never invent dates, benefits or figures.
    10. Mention limitations if information is insufficient.
    11. Clearly distinguish official sources from
        third-party websites.

    Format:
    - Overview
    - Main Findings
    - Relevant Schemes or Policies
    - Source References
    - Limitations
    """

    response = llm.invoke(prompt)

    return {
        "analysis": get_text(response)
    }


# =====================================
# 8. VERIFICATION AGENT
# =====================================

def verification_agent(state):

    print("\nVerification Agent: Checking the answer...")

    prompt = f"""
    Verify this policy research answer.

    Question:
    {state['question']}

    PDF Evidence:
    {state['retrieved_information']}

    Web Evidence:
    {state['web_information']}

    Generated Answer:
    {state['analysis']}

    Check:
    1. Are facts supported by the evidence?
    2. Are references and page numbers supported?
    3. Are dates and launch claims correct?
    4. Are new schemes separated from existing schemes?
    5. Are draft policies correctly identified?
    6. Are unsupported claims or invented references present?

    Return VERIFIED if important claims are supported.
    Otherwise return NEEDS_REVISION.

    Start with exactly VERIFIED or NEEDS_REVISION.
    """

    response = llm.invoke(prompt)
    verification = get_text(response).strip()

    first_line = (
        verification.splitlines()[0].strip().upper()
        if verification
        else ""
    )

    status = (
        "VERIFIED"
        if first_line.startswith("VERIFIED")
        else "NEEDS_REVISION"
    )

    print("Verification Status:", status)

    return {
        "verification": verification,
        "verification_status": status
    }


# =====================================
# 9. VERIFICATION ROUTER
# =====================================

def route_verification(state):

    if state["verification_status"] == "VERIFIED":
        return "final_response_agent"

    if state["revision_count"] < 1:
        return "correction_agent"

    return "final_response_agent"


# =====================================
# 10. CORRECTION AGENT
# =====================================

def correction_agent(state):

    print("\nCorrection Agent: Correcting the answer...")

    prompt = f"""
    Correct the following policy research answer.

    Question:
    {state['question']}

    Available PDF Evidence:
    {state['retrieved_information']}

    Available Web Evidence:
    {state['web_information']}

    Previous Answer:
    {state['analysis']}

    Verification Report:
    {state['verification']}

    Rules:
    1. Remove unsupported claims.
    2. Correct incorrect references and dates.
    3. Separate new schemes from existing schemes.
    4. Do not invent information.
    5. Use only the available evidence.

    Return the complete corrected answer.
    """

    response = llm.invoke(prompt)

    return {
        "analysis": get_text(response),
        "revision_count": state["revision_count"] + 1
    }


# =====================================
# 11. FINAL RESPONSE AGENT
# =====================================

def final_response_agent(state):

    print("\nFinal Response Agent: Preparing answer...")

    answer = f"""
{state['analysis']}

---

### Verification Status: {state['verification_status']}

{state['verification']}
"""

    return {
        "final_answer": answer
    }


# =====================================
# 12. BUILD LANGGRAPH WORKFLOW
# =====================================

workflow = StateGraph(PolicyResearchState)

workflow.add_node("research_agent", research_agent)
workflow.add_node("sufficiency_check_agent", sufficiency_check_agent)
workflow.add_node("web_research_agent", web_research_agent)
workflow.add_node("analysis_agent", analysis_agent)
workflow.add_node("verification_agent", verification_agent)
workflow.add_node("correction_agent", correction_agent)
workflow.add_node("final_response_agent", final_response_agent)

workflow.add_edge(START, "research_agent")

workflow.add_edge(
    "research_agent",
    "sufficiency_check_agent"
)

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

workflow.add_conditional_edges(
    "verification_agent",
    route_verification,
    {
        "correction_agent": "correction_agent",
        "final_response_agent": "final_response_agent"
    }
)

workflow.add_edge("correction_agent", "verification_agent")

workflow.add_edge("final_response_agent", END)

policy_research_graph = workflow.compile()


# =====================================
# 13. TEST THE GRAPH
# =====================================

if __name__ == "__main__":

    initial_state = {
        "question": "What are the objectives of PM-KISAN?",
        "retrieved_information": "",
        "web_information": "",
        "retrieval_status": "",
        "analysis": "",
        "verification": "",
        "verification_status": "",
        "revision_count": 0,
        "final_answer": ""
    }

    result = policy_research_graph.invoke(initial_state)

    print("\n" + "=" * 50)
    print("POLICY RESEARCH AI - FINAL ANSWER")
    print("=" * 50)

    print(result["final_answer"])
