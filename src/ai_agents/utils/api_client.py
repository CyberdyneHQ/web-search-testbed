"""API client utilities for external services."""

import httpx
from typing import Optional, Any


class APIClient:
    """Generic API client for external services."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: int = 30):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    async def get(self, endpoint: str, params: Optional[dict] = None) -> dict[str, Any]:
        """Make a GET request."""
        response = await self.client.get(endpoint, params=params)
        response.raise_for_status()
        return response.json()

    async def post(
        self, endpoint: str, data: Optional[dict] = None, json: Optional[dict] = None
    ) -> dict[str, Any]:
        """Make a POST request."""
        response = await self.client.post(endpoint, data=data, json=json)
        response.raise_for_status()
        return response.json()

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
