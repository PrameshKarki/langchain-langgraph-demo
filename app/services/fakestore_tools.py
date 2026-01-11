"""FakeStore API tools for LangChain integration."""

import logging
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

FAKESTORE_API_BASE = "https://fakestoreapi.com"


class FakeStoreTools:
    """Tools for interacting with FakeStore API."""

    def __init__(self):
        """Initialize FakeStore tools."""
        self.base_url = FAKESTORE_API_BASE
        self.client = httpx.AsyncClient(timeout=30.0)

    async def get_products(self) -> List[Dict[str, Any]]:
        """
        Fetch all products from FakeStore API.

        Returns:
            List of product dictionaries
        """
        try:
            response = await self.client.get(f"{self.base_url}/products")
            response.raise_for_status()
            products = response.json()
            logger.info(f"Retrieved {len(products)} products")
            return products
        except httpx.HTTPError as e:
            logger.error(f"Error fetching products: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in get_products: {e}")
            raise

    async def get_product(self, product_id: int) -> Dict[str, Any]:
        """
        Get a specific product by ID.

        Args:
            product_id: Product ID

        Returns:
            Product dictionary
        """
        try:
            response = await self.client.get(
                f"{self.base_url}/products/{product_id}",
            )
            response.raise_for_status()
            product = response.json()
            logger.info(f"Retrieved product {product_id}")
            return product
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.warning(f"Product {product_id} not found")
                raise ValueError(f"Product {product_id} not found") from e
            raise
        except httpx.HTTPError as e:
            logger.error(f"Error fetching product {product_id}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in get_product: {e}")
            raise

    async def get_categories(self) -> List[str]:
        """
        Get all product categories.

        Returns:
            List of category names
        """
        try:
            response = await self.client.get(f"{self.base_url}/products/categories")
            response.raise_for_status()
            categories = response.json()
            logger.info(f"Retrieved {len(categories)} categories")
            return categories
        except httpx.HTTPError as e:
            logger.error(f"Error fetching categories: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in get_categories: {e}")
            raise

    async def get_products_by_category(self, category: str) -> List[Dict[str, Any]]:
        """
        Get products filtered by category.

        Args:
            category: Category name

        Returns:
            List of product dictionaries
        """
        try:
            response = await self.client.get(
                f"{self.base_url}/products/category/{category}",
            )
            response.raise_for_status()
            products = response.json()
            logger.info(f"Retrieved {len(products)} products in category {category}")
            return products
        except httpx.HTTPError as e:
            logger.error(f"Error fetching products by category {category}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in get_products_by_category: {e}")
            raise

    async def get_cart(self, cart_id: int) -> Dict[str, Any]:
        """
        Get a specific cart by ID.

        Args:
            cart_id: Cart ID

        Returns:
            Cart dictionary
        """
        try:
            response = await self.client.get(f"{self.base_url}/carts/{cart_id}")
            response.raise_for_status()
            cart = response.json()
            logger.info(f"Retrieved cart {cart_id}")
            return cart
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.warning(f"Cart {cart_id} not found")
                raise ValueError(f"Cart {cart_id} not found") from e
            raise
        except httpx.HTTPError as e:
            logger.error(f"Error fetching cart {cart_id}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in get_cart: {e}")
            raise

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()

