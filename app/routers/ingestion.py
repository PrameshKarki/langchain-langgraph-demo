"""Constitution ingestion endpoint router."""

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from app.core.dependencies import get_config
from app.models.schemas import IngestionResponse
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.utils.pdf_processor import PDFProcessor
from app.utils.text_chunker import TextChunker
from app.config import Settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["ingestion"])


@router.post("/constitution", response_model=IngestionResponse)
async def ingest_constitution(
    settings: Settings = Depends(get_config),
) -> IngestionResponse:
    """
    Ingest Constitution PDF and store embeddings in vector database.

    Args:
        settings: Application settings

    Returns:
        Ingestion status and statistics
    """
    try:
        # Initialize services
        pdf_processor = PDFProcessor()
        text_chunker = TextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        embedding_service = EmbeddingService(settings)
        vector_store = VectorStoreService(settings)

        # Initialize vector store
        await vector_store.initialize()

        # Get PDF path
        pdf_path = Path(settings.pdf_path)
        if not pdf_path.is_absolute():
            pdf_path = Path(__file__).parent.parent.parent / pdf_path

        logger.info(f"Starting ingestion of PDF: {pdf_path}")

        # Extract text from PDF
        logger.info("Extracting text from PDF...")
        text = pdf_processor.extract_text(pdf_path)
        if not text:
            raise ValueError("No text extracted from PDF")

        # Chunk the text
        logger.info("Chunking text...")
        chunks = text_chunker.chunk_text(text)
        if not chunks:
            raise ValueError("No chunks created from text")

        logger.info(f"Created {len(chunks)} chunks")

        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = await embedding_service.generate_embeddings_batch(chunks)

        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings",
            )

        # Ensure collection exists
        vector_size = len(embeddings[0]) if embeddings else 1536
        await vector_store.ensure_collection_exists(vector_size=vector_size)

        # Store embeddings
        logger.info("Storing embeddings in vector database...")
        metadatas = [{"chunk_index": i} for i in range(len(chunks))]
        await vector_store.upsert_vectors(embeddings, chunks, metadatas)

        logger.info(f"Successfully ingested {len(chunks)} chunks")

        return IngestionResponse(
            status="success",
            chunks_processed=len(chunks),
            message=f"Successfully ingested {len(chunks)} chunks from the Constitution PDF",
        )

    except FileNotFoundError as e:
        logger.error(f"PDF file not found: {e}")
        raise HTTPException(
            status_code=404,
            detail=f"PDF file not found: {str(e)}",
        ) from e
    except Exception as e:
        logger.error(f"Error ingesting constitution: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting constitution: {str(e)}",
        ) from e

