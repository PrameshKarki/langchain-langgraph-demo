"""Constitution Q&A service using RAG."""

import logging
from typing import List

from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class ConstitutionService:
    """Service for answering questions about the Constitution using RAG."""

    def __init__(
        self,
        vector_store: VectorStoreService,
        embedding_service: EmbeddingService,
        llm_service: LLMService,
    ):
        """Initialize constitution service."""
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.llm_service = llm_service

    async def answer_question(self, question: str) -> str:
        """
        Answer a question about the Constitution using RAG.

        Args:
            question: User's question

        Returns:
            Answer based on retrieved context
        """
        try:
            # Generate embedding for the question
            question_embedding = await self.embedding_service.generate_embedding(
                question,
            )

            # Search for relevant chunks
            search_results = await self.vector_store.search_similar(
                query_vector=question_embedding,
            )

            if not search_results:
                return (
                    "I couldn't find relevant information in the Constitution document. "
                    "Please try rephrasing your question."
                )

            # Build context from retrieved chunks
            context_parts = [
                f"Excerpt {i+1}:\n{result['text']}\n"
                for i, result in enumerate(search_results)
            ]
            context = "\n".join(context_parts)

            # Generate answer using LLM with context
            prompt = f"""You are a helpful assistant answering questions about the Constitution of Nepal.
Use the following excerpts from the Constitution document to answer the question.
If the excerpts don't contain enough information to answer the question, say so.

Constitution Excerpts:
{context}

Question: {question}

Answer based on the Constitution excerpts above:"""

            answer = await self.llm_service.generate_response(prompt)
            return answer

        except Exception as e:
            logger.error(f"Error answering question: {e}")
            raise

