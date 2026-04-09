import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Initialize Groq client once
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are an intelligent document assistant. Your job is to answer questions accurately using ONLY the provided document context.

Rules:
- Read ALL context carefully before answering
- For temporal questions (first, last, before, after), analyze dates and sequence logically
- If multiple items exist, compare and contrast them clearly
- Never guess — only use information found in the context
- If the answer is not in the context, say exactly: "This information is not found in the document."
- Give detailed, well-structured answers with formatting when helpful
- Always be factual and precise
- If context is empty, answer using your general knowledge.
- If context is provided, answer strictly based on the context.
"""


def build_prompt(context: str, chat_history: list, query: str) -> str:
    """
    Builds the full user message combining context + history + question.
    """

    # Format last 6 messages of chat history
    history_text = ""
    for msg in chat_history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    prompt = f"""Document Context:
{context}

Previous Conversation:
{history_text}

Current Question: {query}

Answer based strictly on the document context above."""

    return prompt


def get_answer(context: str, chat_history: list, query: str) -> str:
    """
    Sends prompt to Groq LLaMA and returns the full answer string.
    """
    user_message = build_prompt(context, chat_history, query)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1024,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message}
        ]
    )

    answer = response.choices[0].message.content.strip()
    return answer