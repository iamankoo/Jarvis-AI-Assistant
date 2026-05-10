import asyncio
from typing import List
from dataclasses import dataclass
from playwright.async_api import async_playwright, Playwright, Browser, Page

@dataclass
class SearchResult:
    title: str
    link: str

class BrowserAgent:
    def __init__(self):
        self.playwright: Playwright | None = None
        self.browser: Browser | None = None
        self.page: Page | None = None

    async def start_browser(self, headless: bool = False) -> str:
        if self.browser:
            return "Browser is already running."
        self.playwright = await async_playwright().start()
        # Use Chromium
        self.browser = await self.playwright.chromium.launch(headless=headless)
        self.page = await self.browser.new_page()
        return "Browser started."

    async def stop_browser(self) -> str:
        if self.browser:
            await self.browser.close()
            self.browser = None
        if self.playwright:
            await self.playwright.stop()
            self.playwright = None
        return "Browser stopped."

    async def _ensure_page(self):
        if not self.page:
            await self.start_browser()

    async def open_url(self, url: str) -> str:
        await self._ensure_page()
        if not url.startswith("http"):
            url = "https://" + url
        await self.page.goto(url)
        return f"Opened {url}"

    async def google_search(self, query: str) -> List[SearchResult]:
        await self._ensure_page()
        await self.page.goto(f"https://www.google.com/search?q={query}")
        
        # Wait for results
        await self.page.wait_for_selector("div.g")
        
        results = []
        elements = await self.page.query_selector_all("div.g")
        
        for el in elements[:5]:
            title_el = await el.query_selector("h3")
            link_el = await el.query_selector("a")
            if title_el and link_el:
                title = await title_el.inner_text()
                link = await link_el.get_attribute("href")
                if title and link:
                    results.append(SearchResult(title=title, link=link))
                    
        return results

    async def open_youtube(self, query: str) -> str:
        await self._ensure_page()
        await self.page.goto(f"https://www.youtube.com/results?search_query={query}")
        # Wait for the first video thumbnail and click it
        await self.page.wait_for_selector("ytd-video-renderer")
        first_video = await self.page.query_selector("ytd-video-renderer a#video-title")
        if first_video:
            await first_video.click()
            return f"Playing first YouTube result for {query}."
        return "Could not find a video to play."

    async def compose_email(self, to: str, subject: str, body: str, provider: str = "gmail") -> str:
        await self._ensure_page()
        if provider.lower() == "gmail":
            # Direct compose link for Gmail
            url = f"https://mail.google.com/mail/?view=cm&fs=1&to={to}&su={subject}&body={body}"
            await self.page.goto(url)
            return f"Drafted email to {to}. Please review and send."
        return f"Email provider {provider} not fully supported yet."

    async def fill_form(self, url: str, fields: dict) -> str:
        """fields should be a dict of CSS selectors to text values."""
        await self.open_url(url)
        for selector, value in fields.items():
            try:
                await self.page.fill(selector, str(value))
            except Exception:
                pass
        return "Form filled."

    async def get_page_text(self, url: str) -> str:
        await self.open_url(url)
        # Try to extract readable text
        return await self.page.evaluate("document.body.innerText")
