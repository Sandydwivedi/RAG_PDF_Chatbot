import os
from langchain_community.vectorstores import FAISS
from utils.embedder import get_embeddings

VECTORSTORE_PATH = "vectorstore/faiss_index"


def build_vectorstore(chunks):
    """
    Takes document chunks, creates FAISS vector store, saves to disk.
    """
    embeddings = get_embeddings()

    db = FAISS.from_documents(chunks, embeddings)

    os.makedirs("vectorstore", exist_ok=True)
    db.save_local(VECTORSTORE_PATH)

    return db


def load_vectorstore():
    """
    Loads FAISS vector store from disk if it exists.
    Returns None if not found.
    """
    embeddings = get_embeddings()

    if os.path.exists(VECTORSTORE_PATH):
        db = FAISS.load_local(
            VECTORSTORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        return db

    return None


def expand_query(query: str) -> str:
    """
    Expands the user query with related keywords to improve retrieval.
    Works for any type of document — not resume specific.
    Multiple keywords can match and all expansions are added.
    """

    keywords_map = {
        # ── Temporal ──────────────────────────────────────────────
        "first":    "first initial earliest started began origin",
        "last":     "last latest recent final most recent",
        "when":     "date time year month period duration timeline",
        "before":   "before prior previous earlier preceding",
        "after":    "after following next later subsequent",
        "history":  "history background timeline past evolution",

        # ── Question words ────────────────────────────────────────
        "what":     "definition meaning description overview explanation",
        "how":      "process steps method procedure approach way",
        "why":      "reason cause purpose rationale because",
        "who":      "person name author role responsible individual",
        "where":    "location place address region area country",
        "which":    "comparison options alternative choice select",

        # ── Document structure ────────────────────────────────────
        "summary":  "summary overview conclusion key points abstract",
        "chapter":  "chapter section topic heading part",
        "intro":    "introduction background context overview purpose",
        "conclusion": "conclusion result finding outcome recommendation",
        "find":     "search locate identify mention reference contain",
        "list":     "list all items enumerate every multiple",

        # ── Content types ─────────────────────────────────────────
        "definition": "definition meaning explanation described as refers to",
        "example":  "example instance case illustration such as",
        "compare":  "compare difference similarity versus vs contrast",
        "advantage": "advantage benefit pro strength positive",
        "disadvantage": "disadvantage drawback con weakness negative",
        "recommend": "recommend suggest propose advise best option",

        # ── Data & numbers ────────────────────────────────────────
        "number":   "number amount count total quantity figure statistic",
        "percent":  "percent percentage ratio proportion share",
        "price":    "price cost fee amount value rate charge",
        "result":   "result output outcome performance score metric",

        # ── Legal / formal docs ───────────────────────────────────
        "clause":   "clause section term condition provision article",
        "rule":     "rule regulation policy guideline law requirement",
        "rights":   "rights obligations responsibilities duties entitlement",
        "penalty":  "penalty fine consequence violation breach",

        # ── Research / academic ───────────────────────────────────
        "study":    "study research analysis experiment findings paper",
        "method":   "method methodology approach technique procedure",
        "data":     "data dataset sample size population statistics",
        "author":   "author researcher writer contributor published by",
        "reference": "reference citation source bibliography related work",
    }

    expanded = query
    for kw, expansion in keywords_map.items():
        if kw in query.lower():
            expanded = expanded + " " + expansion  # append all matching expansions

    return expanded


def retrieve_chunks(db, query: str, k: int = 8):
    """
    Takes a query string, expands it, and returns top-k relevant chunks using MMR.
    MMR = Maximum Marginal Relevance (diverse + relevant results).
    Works for any PDF — resume, textbook, legal, research, financial, etc.
    """

    expanded_query = expand_query(query)

    docs = db.max_marginal_relevance_search(
        expanded_query,
        k=k,
        fetch_k=25
    )

    return docs