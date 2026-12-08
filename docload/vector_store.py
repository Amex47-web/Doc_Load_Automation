"""Embeddings (sentence-transformers) and the Pinecone vector index."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from .config import get_settings
from .retry import with_retry

log = logging.getLogger(__name__)


class VectorStoreUnavailable(RuntimeError):
    pass


@dataclass
class Chunk:
    doc_id: str
    page: int
    index: int  # position within the page
    text: str
    lang: str

    @property
    def vector_id(self) -> str:
        return f"{self.doc_id}#{self.page}#{self.index}"


@dataclass
class SearchHit:
    text: str
    page: int
    doc_id: str
    filename: str
    score: float


# ------------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(get_settings().embedding_model, device="cpu")
    log.info("Loaded embedding model %s (max %d tokens)", get_settings().embedding_model, model.max_seq_length)
    return model


def get_chunk_tokenizer():
    """The embedding model's tokenizer, so chunks are never truncated when embedded."""
    return get_embedder().tokenizer


def chunk_token_limit() -> int:
    """Chunk size that fits the embedding model (leaving room for special tokens)."""
    settings = get_settings()
    limit = get_embedder().max_seq_length - 2
    if settings.chunk_tokens > limit:
        log.warning("CHUNK_TOKENS=%d exceeds the embedding model limit; using %d", settings.chunk_tokens, limit)
        return limit
    return settings.chunk_tokens


def embed(texts: list[str]) -> list[list[float]]:
    vectors = get_embedder().encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    return [v.tolist() for v in vectors]


# -------------------------------------------------------------- pinecone
def is_configured() -> bool:
    return bool(get_settings().pinecone_api_key)


@lru_cache(maxsize=1)
def get_index():
    settings = get_settings()
    if not settings.pinecone_api_key:
        raise VectorStoreUnavailable("PINECONE_API_KEY is not set")
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=settings.pinecone_api_key)
    embedder = get_embedder()
    dim = (getattr(embedder, "get_embedding_dimension", None) or embedder.get_sentence_embedding_dimension)()
    name = settings.pinecone_index

    if not pc.has_index(name):
        log.info("Creating Pinecone index %s (dim=%d)", name, dim)
        # Blocks until the index is ready.
        pc.create_index(
            name=name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )

    existing_dim = pc.describe_index(name).dimension
    if existing_dim != dim:
        raise VectorStoreUnavailable(
            f"Pinecone index '{name}' has dimension {existing_dim} but the embedding model produces {dim}. "
            "Use a different PINECONE_INDEX or the matching EMBEDDING_MODEL."
        )
    return pc.Index(name)


def delete_document(doc_id: str) -> int:
    """Remove all vectors of a document (IDs are prefixed with the doc id)."""
    index = get_index()
    ns = get_settings().pinecone_namespace
    removed = 0
    for page in index.list(prefix=f"{doc_id}#", namespace=ns):
        ids = [v.id for v in (page.vectors or [])]
        if ids:
            index.delete(ids=ids, namespace=ns)
            removed += len(ids)
    return removed


def index_chunks(chunks: list[Chunk], filename: str, batch_size: int = 100) -> int:
    if not chunks:
        return 0
    index = get_index()
    ns = get_settings().pinecone_namespace

    try:
        removed = delete_document(chunks[0].doc_id)
    except Exception as exc:  # e.g. the namespace does not exist yet
        log.debug("No stale vectors removed: %s", exc)
        removed = 0
    if removed:
        log.info("Removed %d stale vectors for %s", removed, chunks[0].doc_id)

    vectors = embed([c.text for c in chunks])
    records = [
        {
            "id": c.vector_id,
            "values": v,
            "metadata": {
                "doc_id": c.doc_id,
                "filename": filename,
                "page": c.page,
                "chunk_index": c.index,
                "lang": c.lang,
                "text": c.text,
            },
        }
        for c, v in zip(chunks, vectors)
    ]
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        with_retry(lambda: index.upsert(vectors=batch, namespace=ns, show_progress=False), "Pinecone upsert")
    log.info("Indexed %d chunks in Pinecone", len(records))
    return len(records)


def search(query: str, doc_id: str | None = None, top_k: int | None = None) -> list[SearchHit]:
    """Semantic search, optionally restricted to one document."""
    settings = get_settings()
    index = get_index()
    vector = embed([query])[0]
    kwargs = {
        "vector": vector,
        "top_k": top_k or settings.qna_top_k,
        "include_metadata": True,
        "namespace": settings.pinecone_namespace,
    }
    if doc_id:
        kwargs["filter"] = {"doc_id": {"$eq": doc_id}}
    result = with_retry(lambda: index.query(**kwargs), "Pinecone query")
    hits = []
    for match in result.matches or []:
        md = match.metadata or {}
        hits.append(
            SearchHit(
                text=md.get("text", ""),
                page=int(md.get("page", 0)),
                doc_id=md.get("doc_id", ""),
                filename=md.get("filename", ""),
                score=float(match.score or 0.0),
            )
        )
    return hits
