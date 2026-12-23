
from graph import policy_research_graph


def run_policy_research():

    print("\n========================================")
    print("       POLICYRESEARCH AI")
    print(" Central Government Policy Assistant")
    print("========================================")

    while True:

        question = input(
            "\nAsk your policy research question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("\nThank you for using PolicyResearch AI!")
            break

        if not question:
            print("\nPlease enter a valid question.")
            continue

        print("\nResearching your question...")

        try:

            result = policy_research_graph.invoke(
                {
                    "question": question,
                    "retrieved_information": "",
                    "analysis": "",
                    "verification": "",
                    "final_answer": ""
                }
            )

            print("\n========================================")
            print("             FINAL ANSWER")
            print("========================================")

            print(result["final_answer"])

        except Exception as error:

            print("\nAn error occurred:")
            print(error)


if __name__ == "__main__":

    run_policy_research()
