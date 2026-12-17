
from agent import run_agent, AgentExecutionError
from config import get_settings
from providers.base_provider import ProviderError
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s"
)

MAX_HISTORY = 10


def build_context(history, current_message):
    """Combine recent conversation history with the latest message."""

    conversation = []

    for item in history[-MAX_HISTORY:]:
        conversation.append(
            f"{item['role'].upper()}: {item['content']}"
        )

    conversation.append(f"USER: {current_message}")

    return """
You are a helpful conversational AI assistant.

Use the previous conversation to understand follow-up questions.
Use available tools when necessary.
Do not invent information.
If previous context is insufficient, ask the user to clarify.

CONVERSATION HISTORY:
""" + "\n".join(conversation)


def start_chat():
    settings = get_settings()

    if not settings.api_key:
        raise ValueError("API key is missing. Check your .env file.")

    history = []

    print("\n===================================")
    print("       AI RESEARCH CHATBOT")
    print("===================================")
    print("Ask questions, calculate or research.")
    print("Commands: /clear to reset | /exit to quit")
    print("-----------------------------------")

    while True:
        user_message = input("\nYou: ").strip()

        if not user_message:
            continue

        if user_message.lower() == "/exit":
            print("\nChat session ended. Goodbye!")
            break

        if user_message.lower() == "/clear":
            history.clear()
            print("\nConversation memory cleared.")
            continue

        prompt = build_context(history, user_message)

        try:
            result = run_agent(prompt, settings=settings)

            if result.status != "completed":
                print("\nAssistant: I couldn't complete that request.")
                continue

            answer = result.answer
            print(f"\nAssistant: {answer}")

            history.append({
                "role": "user",
                "content": user_message
            })

            history.append({
                "role": "assistant",
                "content": answer
            })

            print(
                f"\n[Memory: {len(history) // 2} conversation exchanges | "
                f"Tool calls: {result.tool_calls}]"
            )

        except (ProviderError, ValueError) as error:
            print(f"\nAssistant: I encountered an error: {error}")


if __name__ == "__main__":
    try:
        start_chat()
    except (ProviderError, ValueError) as error:
        print(f"Startup error: {error}")
