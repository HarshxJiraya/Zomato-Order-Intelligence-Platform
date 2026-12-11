"""Rebuild the persisted cosine ChromaDB collection from help_center.json."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval import build_chroma_index, retrieve_dense


def main():
    """Build ChromaDB index, verify chunking/embedding invariants, and run a metadata-filtered query."""
    info = build_chroma_index()
    stats = info["chunk_stats"]
    print(f"Collection count: {info['count']}")
    print(f"Embedding dimension: {info['embedding_dim']}")
    print(f"Max policy text length (chars): {stats['max_raw_chars']}")
    print(f"Max indexed '<doc_id>: <text>' length (chars): {stats['max_indexed_chars']}")
    print(
        f"RecursiveCharacterTextSplitter(chunk_size=300) chunks -> "
        f"raw={stats['raw_total_chunks']}, indexed={stats['indexed_total_chunks']}"
    )

    query = "cancelled order refund timeline"
    filtered = retrieve_dense(query, top_k=5, where={"category": "RF"})
    print(f"\nMetadata-filtered query (where={{'category': 'RF'}}): {query!r}")
    for hit in filtered:
        print(
            f"  rank={hit['rank']} doc_id={hit['doc_id']} category={hit['category']} "
            f"sim={hit['score']:.4f} dist={hit['distance']:.4f} -> {hit['text']}"
        )


if __name__ == "__main__":
    main()
