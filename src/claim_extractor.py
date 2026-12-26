
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


KEYWORDS = [
    "詐騙", "防詐", "反詐", "假投資",
    "假貸款", "假愛情", "網路求職",
    "深偽", "釣魚", "金融", "投資",
    "網購", "可疑電話", "交易安全", "假冒"
]


def clean_line(line):
    line = re.sub(r"https?://\S+", "", line)
    line = re.sub(r"^\s*\d+[\.\s、]+", "", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def join_wrapped_titles(text):
    lines = text.splitlines()
    joined_lines = []
    pending = ""

    for line in lines:
        line = clean_line(line)

        if not line:
            continue

        if not pending:
            pending = line
        else:
            # Continue a title if its opening bracket
            # has not yet been closed.
            if pending.count("【") > pending.count("】"):
                pending += " " + line
            else:
                joined_lines.append(pending)
                pending = line

        if pending.count("【") == pending.count("】"):
            joined_lines.append(pending)
            pending = ""

    if pending:
        joined_lines.append(pending)

    return joined_lines


def extract_candidate_topics(text):
    lines = join_wrapped_titles(text)
    topics = []

    for line in lines:
        cleaned = line.strip()

        if len(cleaned) < 6:
            continue

        # Ignore document headings and table headers
        if "鏈結一覽表" in cleaned:
            continue

        if "項次" in cleaned or "主題名稱" in cleaned:
            continue

        if "影片名稱" in cleaned:
            continue

        # Ignore URL fragments
        if any(marker in cleaned.lower() for marker in [
            "youtu.be", "youtube", "si=", "watch?v="
        ]):
            continue

        if any(keyword in cleaned for keyword in KEYWORDS):
            if cleaned not in topics:
                topics.append(cleaned)

    return topics


def extract_topics_from_url(url):
    from src.content_extractor import extract_content

    text = extract_content(url)
    for line in text.splitlines():
        if "EP9" in line or "EP10" in line:
            print("DEBUG:", repr(line))
    return extract_candidate_topics(text)


if __name__ == "__main__":
    url = input("Enter an article or PDF URL: ")

    try:
        topics = extract_topics_from_url(url)

        print("\nCandidate topics:\n")

        if not topics:
            print("No candidate topics found.")

        for number, topic in enumerate(topics, start=1):
            print(f"{number}. {topic}")

    except Exception as error:
        print("Extraction failed:", error)
