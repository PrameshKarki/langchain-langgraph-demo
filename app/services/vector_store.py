"""Qdrant vector store service."""

import logging
from typing import List, Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams

from app.config import Settings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Service for managing vector storage in Qdrant."""

    def __init__(self, settings: Settings):
        """Initialize vector store service."""
        self.settings = settings
        self.client: Optional[AsyncQdrantClient] = None

    async def initialize(self) -> None:
        """Initialize Qdrant client connection."""
        if self.client is None:
            self.client = AsyncQdrantClient(
                url=self.settings.qdrant_url,
                timeout=30,
            )
            logger.info(f"Connected to Qdrant at {self.settings.qdrant_url}")

    async def ensure_collection_exists(self, vector_size: int = 1536) -> None:
        """
        Ensure the collection exists, create if it doesn't.

        Args:
            vector_size: Size of the embedding vectors
        """
        await self.initialize()

        collection_name = self.settings.qdrant_collection_name

        try:
            collections = await self.client.get_collections()
            collection_names = [col.name for col in collections.collections]

            if collection_name not in collection_names:
                await self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Created collection: {collection_name}")
            else:
                logger.info(f"Collection {collection_name} already exists")
        except Exception as e:
            logger.error(f"Error ensuring collection exists: {e}")
            raise

    async def upsert_vectors(
        self,
        vectors: List[List[float]],
        texts: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> None:
        """
        Upsert vectors into the collection.

        Args:
            vectors: List of embedding vectors
            texts: List of corresponding text chunks
            metadatas: Optional list of metadata dictionaries
        """
        await self.initialize()

        if metadatas is None:
            metadatas = [{}] * len(texts)

        points = [
            models.PointStruct(
                id=idx,
                vector=vector,
                payload={"text": text, **metadata},
            )
            for idx, (vector, text, metadata) in enumerate(
                zip(vectors, texts, metadatas),
            )
        ]

        try:
            await self.client.upsert(
                collection_name=self.settings.qdrant_collection_name,
                points=points,
            )
            logger.info(f"Upserted {len(points)} vectors")
        except Exception as e:
            logger.error(f"Error upserting vectors: {e}")
            raise

    async def search_similar(
        self,
        query_vector: List[float],
        top_k: Optional[int] = None,
        score_threshold: float = 0.0,
    ) -> List[dict]:
        """
        Search for similar vectors.

        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            score_threshold: Minimum similarity score threshold

        Returns:
            List of dictionaries with 'text', 'score', and 'metadata' keys
        """
        await self.initialize()

        if top_k is None:
            top_k = self.settings.top_k_results

        try:
            search_results = await self.client.search(
                collection_name=self.settings.qdrant_collection_name,
                query_vector=query_vector,
                limit=top_k,
                score_threshold=score_threshold,
            )

            results = []
            for result in search_results:
                payload = result.payload or {}
                results.append(
                    {
                        "text": payload.get("text", ""),
                        "score": result.score,
                        "metadata": {
                            k: v
                            for k, v in payload.items()
                            if k != "text"
                        },
                    },
                )

            return results
        except Exception as e:
            logger.error(f"Error searching vectors: {e}")
            raise

    async def delete_collection(self) -> None:
        """Delete the collection (use with caution)."""
        await self.initialize()

        try:
            await self.client.delete_collection(
                collection_name=self.settings.qdrant_collection_name,
            )
            logger.warning(f"Deleted collection: {self.settings.qdrant_collection_name}")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise

    async def get_collection_info(self) -> dict:
        """Get information about the collection."""
        await self.initialize()

        try:
            collection_info = await self.client.get_collection(
                collection_name=self.settings.qdrant_collection_name,
            )
            return {
                "name": collection_info.name,
                "vectors_count": collection_info.points_count,
                "config": collection_info.config.dict() if collection_info.config else None,
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            raise

