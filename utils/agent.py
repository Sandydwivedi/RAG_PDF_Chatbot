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

def retrieve_from_pdf(state: AgentState) -> AgentState:
    docs = retrieve_chunks(state["db"], state["question"], k=8)
    context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    return {**state, "context": context}

def check_relevance(state: AgentState) -> str:
    prompt = f"""You are a relevance checker.

Context from PDF:
{state["context"]}

Question: {state["question"]}

Does the context contain enough information to answer the question?
Reply with ONLY one word — YES or NO."""

    response = llm.invoke(prompt)
    decision = response.content.strip().upper()

    if "YES" in decision:
        return "pdf_answer"
    else:
        return "web_search"

def answer_from_pdf(state: AgentState) -> AgentState:
    history_text = ""
    for msg in state.get("chat_history", [])[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    prompt = f"""You are an intelligent document assistant.
Answer using ONLY the PDF context below.
If not found, say "Not found in document."

PDF Context:
{state["context"]}

Previous Conversation:
{history_text}

Question: {state["question"]}

Answer:"""

    response = llm.invoke(prompt)
    return {**state, "answer": response.content.strip(), "source": "pdf"}

def answer_from_web(state: AgentState) -> AgentState:
    web_results = search_web(state["question"])

    history_text = ""
    for msg in state.get("chat_history", [])[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    prompt = f"""You are an intelligent assistant.
The answer was NOT found in the uploaded PDF.
Answer using the web search results below.
Mention that this came from web search, not the PDF.

Web Search Results:
{web_results}

Previous Conversation:
{history_text}

Question: {state["question"]}

Answer:"""

    response = llm.invoke(prompt)
    return {**state, "answer": response.content.strip(), "source": "web"}

def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("retrieve_pdf", retrieve_from_pdf)
    graph.add_node("answer_pdf",   answer_from_pdf)
    graph.add_node("answer_web",   answer_from_web)

    graph.set_entry_point("retrieve_pdf")

    graph.add_conditional_edges(
        "retrieve_pdf",
        check_relevance,
        {
            "pdf_answer": "answer_pdf",
            "web_search": "answer_web"
        }
    )

    graph.add_edge("answer_pdf", END)
    graph.add_edge("answer_web", END)  # ← typo fix kiya

    return graph.compile()

agent = build_agent()

def run_agent(question: str, db, chat_history: list) -> dict:
    result = agent.invoke({
        "question": question,
        "context": "",
        "source": "",
        "answer": "",
        "chat_history": chat_history,
        "db": db
    })
    return {
        "answer": result["answer"],
        "source": result["source"]
    }