"""Batch processing utilities for handling multiple requests."""

import asyncio
import logging
from datetime import datetime
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class BatchRequest(BaseModel):
    """Request for batch processing."""

    id: str
    content: str
    priority: int = 5
    created_at: datetime = None

    def __init__(self, **data):
        if data.get("created_at") is None:
            data["created_at"] = datetime.utcnow()
        super().__init__(**data)


class BatchProcessor:
    """Processes multiple requests in batches."""

    def __init__(self, batch_size: int = 10):
        self.batch_size = batch_size
        self.results_df = pd.DataFrame(columns=["id", "result", "timestamp"])

    async def process_batch(self, requests: list[BatchRequest]) -> list[dict[str, Any]]:
        """Process a batch of requests."""
        tasks = [self._process_single(req) for req in requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for req, result in zip(requests, results):
            if not isinstance(result, Exception):
                new_row = pd.DataFrame(
                    [{"id": req.id, "result": result, "timestamp": datetime.utcnow()}]
                )
                self.results_df = self.results_df.append(new_row, ignore_index=True)

        return [r for r in results if not isinstance(r, Exception)]

    async def _process_single(self, request: BatchRequest) -> str:
        """Process a single request."""
        await asyncio.sleep(0.1)
        return f"Processed: {request.content}"

    def get_statistics(self) -> dict[str, Any]:
        """Get processing statistics."""
        if len(self.results_df) == 0:
            return {"total": 0, "average_time": 0}

        return {
            "total": len(self.results_df),
            "successful": len(self.results_df[self.results_df["result"].notna()]),
            "first_processed": self.results_df["timestamp"].min(),
            "last_processed": self.results_df["timestamp"].max(),
        }

    def export_results(self, filename: str, format: str = "csv"):
        """Export results to file."""
        if format == "csv":
            self.results_df.to_csv(filename, index=False)
        elif format == "excel":
            self.results_df.to_excel(filename, sheetname="Results", index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
