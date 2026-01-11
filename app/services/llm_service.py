"""OpenAI LLM service."""

import logging
from typing import List, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import Settings

logger = logging.getLogger(__name__)


class LLMService:
    """Service for interacting with OpenAI LLM."""

    def __init__(self, settings: Settings):
        """Initialize LLM service."""
        self.settings = settings
        self.llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0.7,
            api_key=settings.openai_api_key,
        )

    async def generate_response(
        self,
        prompt: str,
        system_message: Optional[str] = None,
    ) -> str:
        """
        Generate a response from the LLM.

        Args:
            prompt: User prompt
            system_message: Optional system message

        Returns:
            LLM response text
        """
        try:
            messages = []
            if system_message:
                messages.append(SystemMessage(content=system_message))
            messages.append(HumanMessage(content=prompt))

            response = await self.llm.ainvoke(messages)
            return response.content

        except Exception as e:
            logger.error(f"Error generating LLM response: {e}")
            raise

    async def classify_intent(self, query: str) -> str:
        """
        Classify the intent of a user query.

        Args:
            query: User query

        Returns:
            Intent classification: 'constitution', 'fakestore', or 'general'
        """
        system_prompt = """You are an intent classifier. Classify user queries into one of these categories:
- 'constitution': Questions about the Constitution of Nepal, legal matters, constitutional rights, etc.
- 'fakestore': Questions about products, shopping, e-commerce, categories, carts, etc.
- 'general': General questions that don't fit the above categories

Respond with ONLY the category name (constitution, fakestore, or general), nothing else."""

        try:
            intent = await self.generate_response(query, system_message=system_prompt)
            intent = intent.strip().lower()

            # Validate intent
            valid_intents = ["constitution", "fakestore", "general"]
            if intent not in valid_intents:
                logger.warning(f"Invalid intent '{intent}', defaulting to 'general'")
                return "general"

            return intent

        except Exception as e:
            logger.error(f"Error classifying intent: {e}")
            return "general"

