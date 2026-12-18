"""Help-center retrieval supporting Gemini Embedding API + NumPy/BM25 hybrid and local ChromaDB."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from app.llm import _load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "zomato_help_center"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_EMBEDDING_DIM = 384


def _get_gemini_api_key() -> str:
    """Return Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY."""
    _load_dotenv()
    return (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )


def resolve_embedding_provider() -> str:
    """Resolve active embedding backend ('gemini' or 'local') from environment configuration."""
    _load_dotenv()
    provider = os.environ.get("EMBEDDING_PROVIDER", "auto").strip().lower()
    if provider == "auto":
        return "gemini" if _get_gemini_api_key() else "local"
    if provider in ("gemini", "local"):
        return provider
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER: {provider!r}. Expected 'auto', 'gemini', or 'local'."
    )


@lru_cache(maxsize=1)
def _get_gemini_client() -> httpx.Client:
    """Reuse a persistent HTTPX client for Gemini embedding requests."""
    timeout = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "30"))
    return httpx.Client(timeout=timeout)


def resolve_help_center_path():
    """Return path to help_center.json preferring data/raw/."""
    raw = PROJECT_ROOT / "data" / "raw" / "help_center.json"
    return raw if raw.exists() else PROJECT_ROOT / "data" / "help_center.json"


def load_help_center(path=None):
    """Load the 18 help-center policy records."""
    target = Path(path) if path is not None else resolve_help_center_path()
    return json.loads(target.read_text(encoding="utf-8"))


def format_indexed_doc(record):
    """Format a policy record as '<doc_id>: <text>'."""
    return f"{record['doc_id']}: {record['text']}"


def extract_category_code(doc_id):
    """Extract the two-letter category code after 'ZPOL-'."""
    parts = doc_id.split("-")
    if len(parts) < 2:
        raise ValueError(f"Unexpected doc_id format: {doc_id}")
    return parts[1]


def tokenize_alnum(text):
    """Split text into lowercase alphanumeric tokens so IDs like ZPOL-GC-04 become ['zpol', 'gc', '04']."""
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def get_embedding_model(model_name=EMBEDDING_MODEL_NAME):
    """Load and cache the local sentence-embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def get_cross_encoder(model_name=CROSS_ENCODER_MODEL_NAME):
    """Load and cache the local cross-encoder reranker."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows safely."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def _embed_gemini_batch(
    texts,
    task_type: str = "RETRIEVAL_DOCUMENT",
    dimensionality: int = GEMINI_EMBEDDING_DIM,
) -> np.ndarray:
    """Embed a list of texts via Gemini batchEmbedContents and L2-normalize."""
    api_key = _get_gemini_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER is 'gemini'.")

    model_name = os.environ.get("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL).strip()
    if not model_name.startswith("models/"):
        model_name = f"models/{model_name}"
    base_url = os.environ.get("GEMINI_API_BASE_URL", DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
    url = f"{base_url}/{model_name}:batchEmbedContents"

    requests_payload = [
        {
            "model": model_name,
            "content": {"parts": [{"text": t}]},
            "taskType": task_type,
            "outputDimensionality": dimensionality,
        }
        for t in texts
    ]
    response = _get_gemini_client().post(
        url,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={"requests": requests_payload},
    )
    response.raise_for_status()
    data = response.json()
    vectors = np.asarray([item["values"] for item in data["embeddings"]], dtype=np.float32)
    return _normalize_vectors(vectors)


@lru_cache(maxsize=256)
def _embed_gemini_query(query: str) -> np.ndarray:
    """Embed and cache a single query string via Gemini API."""
    return _embed_gemini_batch([query], task_type="RETRIEVAL_QUERY")[0]


@lru_cache(maxsize=1)
def _get_gemini_doc_index():
    """Embed and cache all help-center policy documents in memory for NumPy cosine search."""
    records = load_help_center()
    docs = [format_indexed_doc(r) for r in records]
    doc_ids = [r["doc_id"] for r in records]
    metadatas = [{"category": extract_category_code(did), "doc_id": did} for did in doc_ids]
    matrix = _embed_gemini_batch(docs, task_type="RETRIEVAL_DOCUMENT")
    return doc_ids, docs, metadatas, matrix


def embed_texts(texts, model_name=EMBEDDING_MODEL_NAME):
    """Encode texts with normalised embeddings using Gemini API or local SentenceTransformer."""
    if resolve_embedding_provider() == "gemini" and model_name == EMBEDDING_MODEL_NAME:
        return _embed_gemini_batch(list(texts), task_type="RETRIEVAL_DOCUMENT")

    model = get_embedding_model(model_name)
    vectors = np.asarray(model.encode(texts, normalize_embeddings=True), dtype=np.float32)
    dim_fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    expected_dim = dim_fn()
    assert vectors.ndim == 2 and vectors.shape[1] == expected_dim, (
        f"Expected shape (N, {expected_dim}), got {vectors.shape}"
    )
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Non-unit embedding norms: {norms}"
    return vectors


def check_chunking(records, chunk_size=300):
    """Measure max character lengths and verify RecursiveCharacterTextSplitter keeps 1 chunk per doc."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=0)
    raw_texts = [r["text"] for r in records]
    indexed_texts = [format_indexed_doc(r) for r in records]
    raw_chunks = [len(splitter.split_text(t)) for t in raw_texts]
    indexed_chunks = [len(splitter.split_text(t)) for t in indexed_texts]
    assert all(c == 1 for c in raw_chunks), f"Raw text split unexpectedly: {raw_chunks}"
    assert all(c == 1 for c in indexed_chunks), f"Indexed text split unexpectedly: {indexed_chunks}"
    return {
        "max_raw_chars": max(len(t) for t in raw_texts),
        "max_indexed_chars": max(len(t) for t in indexed_texts),
        "raw_total_chunks": sum(raw_chunks),
        "indexed_total_chunks": sum(indexed_chunks),
    }


def get_chroma_collection(chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
    """Open an existing persisted cosine ChromaDB collection."""
    import chromadb

    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=collection_name)


def build_chroma_index(chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
    """Rebuild and persist the cosine ChromaDB index from help_center.json."""
    import chromadb

    records = load_help_center()
    chunk_stats = check_chunking(records, chunk_size=300)
    indexed_docs = [format_indexed_doc(r) for r in records]
    doc_ids = [r["doc_id"] for r in records]
    metadatas = [{"category": extract_category_code(did), "doc_id": did} for did in doc_ids]
    embeddings = embed_texts(indexed_docs)

    Path(chroma_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_docs,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )
    return {
        "count": collection.count(),
        "embedding_dim": int(embeddings.shape[1]),
        "chunk_stats": chunk_stats,
        "collection": collection,
    }


def _matches_where(meta: dict, where: dict | None) -> bool:
    """Evaluate simple Chroma-style equality metadata filters."""
    if not where:
        return True
    return all(meta.get(k) == v for k, v in where.items())


def retrieve_dense(query, top_k=10, where=None, chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
    """Retrieve documents by cosine similarity using Gemini+NumPy or persisted ChromaDB."""
    if (
        resolve_embedding_provider() == "gemini"
        and Path(chroma_dir) == CHROMA_DIR
        and collection_name == COLLECTION_NAME
    ):
        doc_ids, docs, metadatas, matrix = _get_gemini_doc_index()
        q_emb = _embed_gemini_query(query)
        sims = matrix @ q_emb
        candidates = [
            (idx, float(sims[idx]))
            for idx in range(len(doc_ids))
            if _matches_where(metadatas[idx], where)
        ]
        candidates.sort(key=lambda item: (-item[1], doc_ids[item[0]]))
        results = []
        for rank, (idx, score) in enumerate(candidates[:top_k], start=1):
            results.append(
                {
                    "doc_id": doc_ids[idx],
                    "text": docs[idx],
                    "category": metadatas[idx].get("category"),
                    "distance": float(1.0 - score),
                    "score": float(score),
                    "rank": rank,
                }
            )
        return results

    collection = get_chroma_collection(chroma_dir=chroma_dir, collection_name=collection_name)
    q_emb = embed_texts([query])[0].tolist()
    n_available = collection.count()
    n_results = min(top_k, n_available)
    kwargs = {
        "query_embeddings": [q_emb],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        kwargs["where"] = where
    res = collection.query(**kwargs)
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    results = []
    for rank, (did, doc_text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        results.append(
            {
                "doc_id": did,
                "text": doc_text,
                "category": meta.get("category"),
                "distance": float(dist),
                "score": float(1.0 - dist),
                "rank": rank,
            }
        )
    return results


@lru_cache(maxsize=1)
def _get_bm25_corpus():
    """Build and cache BM25Okapi over indexed '<doc_id>: <text>' strings."""
    records = load_help_center()
    docs = [format_indexed_doc(r) for r in records]
    doc_ids = [r["doc_id"] for r in records]
    tokenized = [tokenize_alnum(d) for d in docs]
    bm25 = BM25Okapi(tokenized)
    return bm25, doc_ids, docs


def retrieve_bm25(query, top_k=10):
    """Retrieve documents with positive BM25 score over alphanumeric tokens."""
    bm25, doc_ids, docs = _get_bm25_corpus()
    q_tokens = tokenize_alnum(query)
    scores = bm25.get_scores(q_tokens)
    positive = [
        (idx, float(scores[idx]))
        for idx in range(len(doc_ids))
        if scores[idx] > 0.0
    ]
    positive.sort(key=lambda pair: (-pair[1], doc_ids[pair[0]]))
    results = []
    for rank, (idx, sc) in enumerate(positive[:top_k], start=1):
        results.append(
            {
                "doc_id": doc_ids[idx],
                "text": docs[idx],
                "category": extract_category_code(doc_ids[idx]),
                "score": sc,
                "rank": rank,
            }
        )
    return results


def retrieve_hybrid(query, top_k=10, k=60):
    """Fuse top-10 dense and top-10 BM25 rankings using Reciprocal Rank Fusion (k=60)."""
    dense_hits = retrieve_dense(query, top_k=10)
    bm25_hits = retrieve_bm25(query, top_k=10)

    rrf_scores = {}
    doc_lookup = {}
    for hit in dense_hits:
        did = hit["doc_id"]
        doc_lookup[did] = hit
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k + hit["rank"])
    for hit in bm25_hits:
        did = hit["doc_id"]
        if did not in doc_lookup:
            doc_lookup[did] = hit
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k + hit["rank"])

    ordered = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))
    results = []
    for rank, (did, sc) in enumerate(ordered[:top_k], start=1):
        base = doc_lookup[did]
        results.append(
            {
                "doc_id": did,
                "text": base["text"],
                "category": base.get("category"),
                "score": float(sc),
                "rank": rank,
            }
        )
    return results


def retrieve_reranked(query, top_k=10):
    """Re-order the hybrid top-10 candidates using a local cross-encoder (falls back to hybrid in API mode)."""
    if resolve_embedding_provider() != "local":
        return retrieve_hybrid(query, top_k=top_k)

    candidates = retrieve_hybrid(query, top_k=10)
    if not candidates:
        return []
    cross_encoder = get_cross_encoder()
    pairs = [(query, c["text"]) for c in candidates]
    ce_scores = cross_encoder.predict(pairs)
    scored = list(zip(candidates, ce_scores))
    scored.sort(key=lambda item: (-float(item[1]), item[0]["doc_id"]))
    results = []
    for rank, (cand, sc) in enumerate(scored[:top_k], start=1):
        results.append(
            {
                "doc_id": cand["doc_id"],
                "text": cand["text"],
                "category": cand.get("category"),
                "score": float(sc),
                "rank": rank,
            }
        )
    return results


RETRIEVERS = {
    "dense": retrieve_dense,
    "bm25": retrieve_bm25,
    "hybrid": retrieve_hybrid,
    "reranked": retrieve_reranked,
}
