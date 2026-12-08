from qdrant_client import QdrantClient, models as qm
from app.config import settings

c = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60)
c.delete(
    settings.collection,
    points_selector=qm.FilterSelector(filter=qm.Filter(must=[
        qm.FieldCondition(key="company_key", match=qm.MatchValue(value="string")),
        qm.FieldCondition(key="fiscal_year", match=qm.MatchValue(value=0)),
    ])),
)
print("done")