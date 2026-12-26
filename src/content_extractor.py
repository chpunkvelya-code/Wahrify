
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from io import BytesIO


# =========================================================
# 1. EXTRACT TEXT FROM A WEBPAGE
# =========================================================

def extract_webpage(url):
    """Extract readable text from an ordinary webpage."""

    response = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove unnecessary webpage elements
    for element in soup([
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside"
    ]):
        element.decompose()

    text = soup.get_text(separator=" ", strip=True)

    return text


# =========================================================
# 2. EXTRACT TEXT FROM A PDF
# =========================================================

def extract_pdf(url):
    """Download a PDF and extract its text."""

    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    response.raise_for_status()

    reader = PdfReader(BytesIO(response.content))

    pages = []

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            pages.append(page_text)

    return "\n".join(pages)


# =========================================================
# 3. DETERMINE CONTENT TYPE
# =========================================================

def extract_content(url):
    """Identify the URL type and extract its content."""

    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    response.raise_for_status()

    content_type = response.headers.get(
        "Content-Type", ""
    ).lower()

    # PDF
    if (
        "application/pdf" in content_type
        or url.lower().split("?")[0].endswith(".pdf")
    ):
        reader = PdfReader(BytesIO(response.content))

        pages = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                pages.append(page_text)

        text = "\n".join(pages)

    # HTML webpage
    elif "text/html" in content_type:

        soup = BeautifulSoup(response.text, "html.parser")

        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside"
        ]):
            element.decompose()

        text = soup.get_text(separator=" ", strip=True)

    else:
        raise ValueError(
            f"Unsupported content type: {content_type}"
        )

    # Check whether text was extracted
    if not text.strip():
        raise ValueError(
            "No readable text was extracted."
        )

    # Limit the amount of extracted text
    return text[:20000]


# =========================================================
# 4. TEST THE EXTRACTOR
# =========================================================

if __name__ == "__main__":

    url = input("Enter an article or PDF URL: ")

    try:
        content = extract_content(url)

        print("\nExtracted content:\n")
        print(content)

        print("\n" + "=" * 50)
        print("Extraction successful!")
        print("Characters extracted:", len(content))

    except requests.exceptions.RequestException as error:
        print("\nNetwork error:", error)

    except Exception as error:
        print("\nExtraction failed:", error)
