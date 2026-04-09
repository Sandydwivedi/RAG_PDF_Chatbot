from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embeddings():
    """
    Returns a HuggingFace embedding model.
    Uses all-MiniLM-L6-v2 — small, fast, free, no API key needed.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return embeddings