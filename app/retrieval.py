"""ChromaDB index builder and four retrieval strategies (dense, BM25, RRF hybrid, cross-encoder)."""

from functools import lru_cache
import json
from pathlib import Path
import re
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "zomato_help_center"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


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
    """Load and cache the sentence-embedding model."""
    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def get_cross_encoder(model_name=CROSS_ENCODER_MODEL_NAME):
    """Load and cache the cross-encoder reranker."""
    return CrossEncoder(model_name)


def embed_texts(texts, model_name=EMBEDDING_MODEL_NAME):
    """Encode texts with normalised embeddings and assert dimension and unit length."""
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
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=collection_name)


def build_chroma_index(chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
    """Rebuild and persist the cosine ChromaDB index from help_center.json."""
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


def retrieve_dense(query, top_k=10, where=None, chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
    """Retrieve documents by cosine similarity (1 - cosine distance) from ChromaDB."""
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
    """Re-order the hybrid top-10 candidates using a local cross-encoder."""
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
