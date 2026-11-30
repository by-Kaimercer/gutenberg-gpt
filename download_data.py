"""Download the selected novels from an official Project Gutenberg mirror.

The mirror is listed by Project Gutenberg's mirroring documentation. Files are
fetched sequentially with a delay; raw downloads are ignored by git.
"""
import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

BASE = "https://mirror.cs.odu.edu/gutenberg-epub"
BOOKS = [
    (1342, "Pride and Prejudice", "Jane Austen"),
    (161, "Sense and Sensibility", "Jane Austen"),
    (158, "Emma", "Jane Austen"),
    (105, "Persuasion", "Jane Austen"),
    (121, "Northanger Abbey", "Jane Austen"),
    (141, "Mansfield Park", "Jane Austen"),
    (98, "A Tale of Two Cities", "Charles Dickens"),
    (1400, "Great Expectations", "Charles Dickens"),
    (730, "Oliver Twist", "Charles Dickens"),
    (766, "David Copperfield", "Charles Dickens"),
    (1023, "Bleak House", "Charles Dickens"),
    (967, "Nicholas Nickleby", "Charles Dickens"),
    (1260, "Jane Eyre", "Charlotte Bronte"),
    (768, "Wuthering Heights", "Emily Bronte"),
    (969, "The Tenant of Wildfell Hall", "Anne Bronte"),
    (9182, "Villette", "Charlotte Brontë"),
    (145, "Middlemarch", "George Eliot"),
    (550, "Silas Marner", "George Eliot"),
    (6688, "The Mill on the Floss", "George Eliot"),
    (507, "Adam Bede", "George Eliot"),
    (110, "Tess of the d'Urbervilles", "Thomas Hardy"),
    (153, "Jude the Obscure", "Thomas Hardy"),
    (27, "Far from the Madding Crowd", "Thomas Hardy"),
    (122, "The Return of the Native", "Thomas Hardy"),
    (143, "The Mayor of Casterbridge", "Thomas Hardy"),
    (482, "The Woodlanders", "Thomas Hardy"),
    (84, "Frankenstein", "Mary Shelley"),
    (174, "The Picture of Dorian Gray", "Oscar Wilde"),
    (345, "Dracula", "Bram Stoker"),
    (1661, "The Adventures of Sherlock Holmes", "Arthur Conan Doyle"),
]
# Four complete novels are never seen during training or tokenizer fitting.
VAL_IDS = {105, 969, 550, 27}
START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)


def strip_gutenberg(text):
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    start = START.search(text)
    end = END.search(text)
    if not start or not end or end.start() <= start.end():
        raise ValueError("Could not identify both Project Gutenberg markers")
    return text[start.end():end.start()].strip() + "\n"


def download(url, path, delay):
    if path.exists():
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": "gutenberg-gpt/1.0 (30-book educational corpus)"})
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                content = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            time.sleep(delay)
            return content
        except Exception as exc:
            last_error = exc
            time.sleep(delay * (attempt + 2))
    raise RuntimeError(f"Failed {url}: {last_error}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=2.0)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    raw = root / "data" / "raw"
    clean = root / "data" / "clean"
    manifest = []
    for book_id, title, author in BOOKS:
        url = f"{BASE}/{book_id}/pg{book_id}.txt"
        print(f"{book_id}: {title}", flush=True)
        content = download(url, raw / f"pg{book_id}.txt", args.delay)
        text = content.decode("utf-8-sig")
        header = text[:text.find("*** START")]
        title_match = re.search(r"^Title:\s*(.+)$", header, re.M)
        author_match = re.search(r"^Author:\s*(.+)$", header, re.M)
        if not title_match or title.lower() not in title_match.group(1).lower():
            raise ValueError(f"Title mismatch for {book_id}: {title_match.group(1) if title_match else 'missing'}")
        surname = author.split()[-1].lower().replace("ë", "e")
        if not author_match or surname not in author_match.group(1).lower().replace("ë", "e"):
            raise ValueError(f"Author mismatch for {book_id}: {author_match.group(1) if author_match else 'missing'}")
        stripped = strip_gutenberg(text)
        clean.mkdir(parents=True, exist_ok=True)
        (clean / f"pg{book_id}.txt").write_text(stripped, encoding="utf-8")
        manifest.append({
            "id": book_id, "title": title, "author": author, "url": url,
            "split": "val" if book_id in VAL_IDS else "train",
            "raw_bytes": len(content), "clean_bytes": len(stripped.encode("utf-8")),
            "sha256": hashlib.sha256(stripped.encode("utf-8")).hexdigest(),
        })
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Downloaded {len(manifest)} books; {sum(x['clean_bytes'] for x in manifest) / 1e6:.2f} MB clean")


if __name__ == "__main__":
    main()
