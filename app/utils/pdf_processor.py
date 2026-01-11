"""PDF text extraction utilities."""

import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader

logger = logging.getLogger(__name__)


class PDFProcessor:
    """Service for extracting text from PDF files."""

    @staticmethod
    def extract_text(pdf_path: str | Path) -> str:
        """
        Extract all text from a PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text as a single string
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(f"Extracting text from PDF: {pdf_path}")

        try:
            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()

            total_pages = len(documents)
            logger.info(f"Processing {total_pages} pages")

            full_text = []
            for page_num, doc in enumerate(documents, 1):
                text = doc.page_content
                if text:
                    full_text.append(text)
                    if page_num % 50 == 0:
                        logger.info(f"Processed {page_num}/{total_pages} pages")

            extracted_text = "\n\n".join(full_text)
            logger.info(f"Extracted {len(extracted_text)} characters from PDF")
            return extracted_text

        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            raise

    @staticmethod
    def extract_text_by_pages(pdf_path: str | Path) -> List[str]:
        """
        Extract text from PDF, returning a list of page texts.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of text strings, one per page
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        try:
            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()

            page_texts = []
            for doc in documents:
                text = doc.page_content
                if text:
                    page_texts.append(text)

            return page_texts

        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            raise

