"""Text chunking utilities for embeddings."""

import logging
from typing import List

logger = logging.getLogger(__name__)


class TextChunker:
    """Service for splitting text into chunks for embedding."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize text chunker.

        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.

        Args:
            text: Input text to chunk

        Returns:
            List of text chunks
        """
        if not text:
            return []

        # Clean and normalize text
        text = text.strip().replace("\n\n", "\n")

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            # Calculate end position
            end = start + self.chunk_size

            # If we're not at the end, try to break at a sentence boundary
            if end < text_length:
                # Look for sentence endings within the last 200 chars
                search_start = max(start, end - 200)
                for delimiter in [". ", ".\n", "\n\n", "! ", "? "]:
                    last_occurrence = text.rfind(delimiter, search_start, end)
                    if last_occurrence != -1:
                        end = last_occurrence + len(delimiter)
                        break

            # Extract chunk
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= text_length:
                break

        logger.info(f"Chunked text into {len(chunks)} chunks")
        return chunks

    def chunk_texts(self, texts: List[str]) -> List[str]:
        """
        Chunk multiple texts.

        Args:
            texts: List of texts to chunk

        Returns:
            List of all chunks from all texts
        """
        all_chunks = []
        for text in texts:
            chunks = self.chunk_text(text)
            all_chunks.extend(chunks)

        return all_chunks

