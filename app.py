
import streamlit as st

from graph import policy_research_graph


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Policy Research AI Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. APPLICATION TITLE
# ==========================================

st.title("📚 Policy Research AI Assistant")

st.subheader(
    "Central Government Policy Research Assistant"
)

st.write(
    "Research, understand and analyse Central Government "
    "policies using AI."
)

st.divider()


# ==========================================
# 3. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("About PolicyResearch AI")

    st.write(
        """
        PolicyResearch AI helps users:

        - Research government policies
        - Understand policy objectives
        - Analyse eligibility and benefits
        - Retrieve information from policy documents
        - Generate research-based answers
        """
    )

    st.divider()

    st.caption(
        "Information assistant only. "
        "Always verify important decisions against "
        "official government documents."
    )

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# 4. CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 5. USER INPUT
# ==========================================

question = st.chat_input(
    "Ask a question about Central Government policies..."
)


# ==========================================
# 6. PROCESS USER QUESTION
# ==========================================

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)


    with st.chat_message("assistant"):

        with st.spinner(
            "Researching government policies..."
        ):

            try:

                result = policy_research_graph.invoke({

                    "question": question,

                    "retrieved_information": "",

                    "web_information": "",

                    "retrieval_status": "",

                    "analysis": "",

                    "verification": "",

                    "verification_status": "",

                    "revision_count": 0,

                    "final_answer": ""

                })

                answer = result["final_answer"]

                st.markdown(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as error:

                st.error(
                    f"Unable to process your question: {error}"
                )
