"""Process-wide singletons: ONNX models + Qdrant client (Cloud or local disk), loaded once."""
import threading
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models as qm
from .config import settings


def make_client(local_path: str) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=60)
    return QdrantClient(path=local_path)


class State:
    dense: TextEmbedding
    sparse: SparseTextEmbedding
    reranker: TextCrossEncoder
    qdrant: QdrantClient
    lock = threading.RLock()
    registry: dict | None = None


state = State()


def load_all() -> None:
    c = settings.model_cache
    state.dense = TextEmbedding(settings.dense_model, cache_dir=c)
    state.sparse = SparseTextEmbedding(settings.sparse_model, cache_dir=c)
    state.reranker = TextCrossEncoder(settings.reranker_model, cache_dir=c)
    state.qdrant = make_client(settings.qdrant_path)
    if not state.qdrant.collection_exists(settings.collection):
        state.qdrant.create_collection(
            settings.collection,
            vectors_config={"dense": qm.VectorParams(size=384, distance=qm.Distance.COSINE)},
            sparse_vectors_config={"sparse": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
    if settings.qdrant_url:  # payload indexes make filtered search fast on the server
        for field, schema in (("company_key", "keyword"), ("fiscal_year", "integer"),
                              ("chunk_type", "keyword"), ("source_file", "keyword")):
            try:
                state.qdrant.create_payload_index(settings.collection, field, field_schema=schema)
            except Exception as e:
                print(f"[warn] payload index {field}: {e}")
    list(state.dense.embed(["warmup"]))
    list(state.sparse.embed(["warmup"]))
    list(state.reranker.rerank("warmup", ["warmup"]))


def scroll_payloads(fields: list[str], scroll_filter: qm.Filter | None = None) -> list[dict]:
    out, offset = [], None
    while True:
        with state.lock:
            pts, offset = state.qdrant.scroll(
                settings.collection, limit=512, offset=offset,
                scroll_filter=scroll_filter, with_payload=fields, with_vectors=False)
        out += [p.payload for p in pts]
        if offset is None:
            return out