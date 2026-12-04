"""Bounded Firecrawl extraction client for scientific source pages. Env-only credentials."""

import asyncio
import json
import os
import urllib.request

FIRECRAWL_ENDPOINT = "https://api.firecrawl.dev/v1/scrape"


def _api_key():
    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        raise RuntimeError("FIRECRAWL_API_KEY is required and must come from the environment")
    return key


def _post(payload, timeout):
    request = urllib.request.Request(
        FIRECRAWL_ENDPOINT, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https endpoint
        return json.loads(response.read().decode())


async def extract(url, timeout=30.0):
    """Extract main text and metadata from a page; returns {url, markdown, title, license}."""
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError("url must be an https URL")
    payload = {"url": url, "formats": ["markdown", "links"], "onlyMainContent": True}
    data = await asyncio.to_thread(_post, payload, timeout)
    body = data.get("data", data)
    return {"url": url, "markdown": body.get("markdown", ""),
            "title": (body.get("metadata") or {}).get("title", ""),
            "license": (body.get("metadata") or {}).get("license")}


async def extract_many(urls, concurrency=2):
    """Extract several URLs with bounded concurrency, preserving order."""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    semaphore = asyncio.Semaphore(concurrency)

    async def one(url):
        async with semaphore:
            return await extract(url)

    return await asyncio.gather(*(one(u) for u in urls))
