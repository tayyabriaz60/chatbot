"""
Crawl memaar.pk and save clean markdown for each page.
Run from anywhere: python scraper/crawl_memaar.py
(or "python crawl_memaar.py" from inside the scraper/ folder)
"""

import asyncio
import os
import re
from pathlib import Path

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy

OUTPUT_DIR = str(Path(__file__).resolve().parent.parent / "data" / "pages")
START_URL = "https://memaar.pk"

config = CrawlerRunConfig(
    stream=True,  # save each page as it arrives (don't wait for full crawl)
    deep_crawl_strategy=BFSDeepCrawlStrategy(
        max_depth=2,
        max_pages=60,
        include_external=False,
    ),
)


def safe_filename(url: str) -> str:
    name = re.sub(r"^https?://", "", url)
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_")
    return (name or "home") + ".md"


def save_result(result) -> bool:
    if not result.success:
        print(f"[SKIP] Failed: {result.url}")
        return False

    content = None
    if result.markdown:
        content = getattr(result.markdown, "fit_markdown", None) or getattr(
            result.markdown, "raw_markdown", None
        )

    if not content:
        print(f"[SKIP] No content: {result.url}")
        return False

    filename = safe_filename(result.url)
    filepath = os.path.join(OUTPUT_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"# Source: {result.url}\n\n")
        f.write(content)

    print(f"[SAVED] {result.url} -> {filepath}")
    return True


async def safe_close(crawler) -> None:
    try:
        await crawler.close()
    except Exception as exc:
        print(f"[WARN] Browser close issue (pages already saved): {exc}")


async def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    crawler = AsyncWebCrawler()
    saved = 0

    try:
        await crawler.start()
        stream = await crawler.arun(START_URL, config=config)

        async for result in stream:
            if save_result(result):
                saved += 1

    finally:
        await safe_close(crawler)

    print(f"\nDone. Saved {saved} pages to {OUTPUT_DIR}/")


if __name__ == "__main__":
    asyncio.run(main())
