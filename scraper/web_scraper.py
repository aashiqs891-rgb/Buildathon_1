import re
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"

OUTPUT_FILE = BASE_DIR / "data" / "processed" / "tnau_paddy_schemes.md"

def scrape_to_markdown(url: str, output_path: str) -> None:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    print(f"Fetching {url} ...")
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    # Handle encoding safely (older government/agri portals often use latin-1 or utf-8)
    response.encoding = response.apparent_encoding

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise elements that pollute chatbot/RAG context
    for tag in soup(["script", "style", "noscript", "iframe", "header", "footer", "nav"]):
        tag.decompose()

    # Try to target the main content area; fall back to full <body>
    main_content = soup.find("body") or soup

    # Convert HTML to Markdown (preserving ATX headings like # and ##, plus tables)
    raw_markdown = md(
        str(main_content),
        heading_style="ATX",
        bullets="-",
        strip=["img", "a"]  # Remove broken relative links/icons; drop "a" if you want links kept
    )

    # Clean up excessive blank lines and trailing spaces for cleaner RAG chunking
    cleaned_lines = [line.rstrip() for line in raw_markdown.splitlines()]
    cleaned_md = "\n".join(cleaned_lines)
    cleaned_md = re.sub(r"\n{3,}", "\n\n", cleaned_md).strip()

    # Prepend metadata header (useful for chatbot source citation)
    final_output = (
        f"# TNAU Agritech Portal - Paddy Schemes\n\n"
        f"**Source:** {url}\n\n"
        f"---\n\n"
        f"{cleaned_md}\n"
    )
    # Create the output folder if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_output)

    print(f"Done! Saved clean Markdown to: {output_path}")


if __name__ == "__main__":
    scrape_to_markdown(URL, OUTPUT_FILE)