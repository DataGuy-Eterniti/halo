"""Bounded async Tavily search/extract client. Credentials come from the environment only."""

import asyncio
import json
import os
import urllib.request

TAVILY_ENDPOINT = "https://api.tavily.com/search"


def _api_key():
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("TAVILY_API_KEY is required and must come from the environment")
    return key


def _post(payload, timeout):
    request = urllib.request.Request(
        TAVILY_ENDPOINT, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https endpoint
        return json.loads(response.read().decode())


async def search(query, max_results=5, timeout=20.0):
    """Return a list of {title, url, content, score} results, bounded by max_results."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")
    if type(max_results) is not int or not 1 <= max_results <= 20:
        raise ValueError("max_results must be in [1, 20]")
    payload = {"api_key": _api_key(), "query": query, "max_results": max_results,
               "search_depth": "advanced", "include_answer": False, "include_raw_content": False}
    data = await asyncio.to_thread(_post, payload, timeout)
    results = data.get("results", [])
    return [{"title": r.get("title", ""), "url": r.get("url", ""),
             "content": r.get("content", ""), "score": r.get("score", 0.0)} for r in results]


async def search_many(queries, max_results=5, concurrency=3):
    """Search several queries with bounded concurrency; preserves input order."""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    semaphore = asyncio.Semaphore(concurrency)

    async def one(query):
        async with semaphore:
            return await search(query, max_results)

    return await asyncio.gather(*(one(q) for q in queries))
