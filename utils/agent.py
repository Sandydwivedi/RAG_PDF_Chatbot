import os
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from utils.retriever import retrieve_chunks
from utils.web_search import search_web

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)

class AgentState(TypedDict):
    question: str
    context: str
    source: str
    answer: str
    chat_history: list
    db: object

# ── Node 1: PDF se chunks retrieve karo ───────────────
def retrieve_from_pdf(state: AgentState) -> AgentState:
    docs = retrieve_chunks(state["db"], state["question"], k=8)
    context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    return {**state, "context": context}

# ── Node 2: Decide karo kahan se answer lena hai ──────
def check_relevance(state: AgentState) -> str:

    # Short conversational messages
    conversational = [
        "ok", "got it", "thanks", "thank you", "okay",
        "alright", "sure", "great", "nice", "cool",
        "understood", "i see", "hmm", "yes", "no",
        "bye", "hello", "hi", "hey", "good", "perfect",
        "awesome", "makes sense", "clear", "ok got it",
        "ok thanks", "got it thanks", "sounds good"
    ]

    query_lower = state["question"].lower().strip()

    # Agar conversational message hai
    if query_lower in conversational or len(query_lower.split()) <= 2:
        return "conversational"

    # Chat history format karo
    history_text = ""
    for msg in state.get("chat_history", [])[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    # PDF relevance check with history
    prompt = f"""You are a relevance checker for a PDF chatbot.

Previous Conversation:
{history_text}

PDF Context:
{state["context"]}

Current Question: {state["question"]}

Instructions:
- If current question is a follow-up to previous conversation, check if previous answer already has the info
- If PDF context has enough information to answer, reply YES
- If PDF context does not have the information, reply NO
- Always consider full conversation context

Reply with ONLY one word — YES or NO."""

    response = llm.invoke(prompt)
    decision = response.content.strip().upper()

    if "YES" in decision:
        return "pdf_answer"
    else:
        return "web_search"

# ── Node 3: PDF se answer do ──────────────────────────
def answer_from_pdf(state: AgentState) -> AgentState:

    # Full history as messages list
    chat_history = state.get("chat_history", [])
    history_messages = []

    for msg in chat_history[-6:]:
        history_messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    # Current question with context
    current_message = f"""PDF Context:
{state["context"]}

Based on the above PDF context and our conversation history, answer this:
{state["question"]}

Important: If the question refers to something from previous conversation 
(like "bigger number", "that person", "it", "he", "she", "the result"),
use the conversation history to understand what is being referred to.

If answer not found in PDF, say "Not found in document." """

    history_messages.append({
        "role": "user",
        "content": current_message
    })

    response = llm.invoke(history_messages)
    return {**state, "answer": response.content.strip(), "source": "pdf"}

# ── Node 4: Web search fallback ───────────────────────
def answer_from_web(state: AgentState) -> AgentState:

    chat_history = state.get("chat_history", [])

    history_text = ""
    for msg in chat_history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    # Pehle query resolve karo history se
    resolve_prompt = f"""Given this conversation history:
{history_text}

Current question: "{state["question"]}"

If the current question refers to something from history
(like "bigger number", "that", "it", "the result", "him", "her"),
rewrite it as a complete standalone question.

Example:
History: "10 is greater than 2"
Question: "multiply the bigger number by 10"
Rewritten: "multiply 10 by 10"

Just return the rewritten question, nothing else."""

    resolved = llm.invoke(resolve_prompt)
    resolved_query = resolved.content.strip()

    # Resolved query se web search karo
    web_results = search_web(resolved_query)

    # Full history as messages
    history_messages = []
    for msg in chat_history[-6:]:
        history_messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    current_message = f"""Web Search Results:
{web_results}

Answer this question keeping conversation history in mind:
{state["question"]}

Resolved question was: {resolved_query}

Mention that this information came from web search, not the PDF."""

    history_messages.append({
        "role": "user",
        "content": current_message
    })

    response = llm.invoke(history_messages)
    return {**state, "answer": response.content.strip(), "source": "web"}

# ── Node 5: Conversational reply ──────────────────────
def answer_conversational(state: AgentState) -> AgentState:

    chat_history = state.get("chat_history", [])
    history_messages = []

    for msg in chat_history[-6:]:
        history_messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    history_messages.append({
        "role": "user",
        "content": f"""User said: "{state["question"]}"
        
Reply naturally and briefly based on conversation context.
If user said thanks/ok/got it — acknowledge warmly and ask if they need more help."""
    })

    response = llm.invoke(history_messages)
    return {
        **state,
        "answer": response.content.strip(),
        "source": "conversational"
    }

# ── Build LangGraph ───────────────────────────────────
def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("retrieve_pdf",          retrieve_from_pdf)
    graph.add_node("answer_pdf",            answer_from_pdf)
    graph.add_node("answer_web",            answer_from_web)
    graph.add_node("answer_conversational", answer_conversational)

    graph.set_entry_point("retrieve_pdf")

    graph.add_conditional_edges(
        "retrieve_pdf",
        check_relevance,
        {
            "pdf_answer":     "answer_pdf",
            "web_search":     "answer_web",
            "conversational": "answer_conversational"
        }
    )

    graph.add_edge("answer_pdf",            END)
    graph.add_edge("answer_web",            END)
    graph.add_edge("answer_conversational", END)

    return graph.compile()

agent = build_agent()

def run_agent(question: str, db, chat_history: list) -> dict:
    result = agent.invoke({
        "question": question,
        "context":  "",
        "source":   "",
        "answer":   "",
        "chat_history": chat_history,
        "db": db
    })
    return {
        "answer": result["answer"],
        "source": result["source"]
    }