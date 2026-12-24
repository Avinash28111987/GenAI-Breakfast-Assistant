from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


def main():
    load_dotenv()

    print("Healthy Breakfast Idea Generator")
    ingredients = input("What ingredients do you have? ").strip()
    dietary_needs = input("Any dietary needs? (Enter for none) ").strip() or "none"
    prep_time = input("How many minutes do you have? ").strip()

    model = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.7,
        streaming=True,
    )

    system_message = SystemMessage(
        content=(
            "You suggest practical, healthy breakfast ideas. "
            "Respect the user's dietary needs and time limit. "
            "Keep suggestions clear and easy to follow. "
            "Whenever the user asks for breakfast ideas, provide exactly five ideas. "
            "Number them from 1 to 5, with one idea per line. "
            "Do not provide a sixth idea."
        )
    )

    preferences_message = HumanMessage(
        content=(
            f"My breakfast preferences are:\n"
            f"- Ingredients available: {ingredients}\n"
            f"- Dietary needs: {dietary_needs}\n"
            f"- Time available: {prep_time}\n\n"
            "Give me exactly five healthy breakfast ideas. "
            "Format them as a numbered list from 1 to 5, with one idea per line."
        )
    )

    history = [system_message, preferences_message]

    print("\nI’ll suggest five ideas, then you can ask follow-up questions.")
    print("Type 'quit' to exit.")

    while True:
        user_text = input("\nYou: ").strip()

        if user_text.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        if not user_text:
            continue

        history.append(HumanMessage(content=user_text))

        print("\nBreakfast assistant:\n")
        reply_text = ""

        for chunk in model.stream(history):
            if chunk.content:
                print(chunk.content, end="", flush=True)
                reply_text += chunk.content

        print()
        history.append(AIMessage(content=reply_text))


if __name__ == "__main__":
    main()