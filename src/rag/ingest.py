"""
RAG ingestion pipeline — Phase 3.
PDF → clean text → semantic chunks → ChromaDB store.

Run to build the store:
    python -m src.rag.ingest

Chunking strategy: Perkins manual uses SMCS documentation IDs (e.g. i01798135)
immediately before each troubleshooting entry title. These IDs are the natural
section boundary markers — more reliable than double-newline heuristics because
the PDF extraction produces single newlines within content.
"""

import re
from typing import Any

_SMCS_CODE_RE = re.compile(r"^i\d{7,}$")

# Prefixes that mark the start of the entry body — anything starting with these
# is NOT part of the section title.
_BODY_STARTER_PREFIXES: tuple[str, ...] = (
    "Probable Cause",
    "Recommended Action",
    "NOTICE",
    "Warning",
    "Note",
    "Caution",
    "SMCS",
    "Do not",
    "This procedure",
)

_SPACED_CHARS_RE = re.compile(r"(?<!\w)([A-Za-z])( [A-Za-z]){2,}(?!\w)")
_PERKINS_HEADER_RE = re.compile(r"RENR\d+-\d+\s*\d*")
_PAGE_NUMBER_RE = re.compile(r"^\s*\d+\s*$", re.MULTILINE)
# Running chapter headers that repeat on every page and are not symptom titles
_RUNNING_HEADER_RE = re.compile(
    r"(?m)^(Troubleshooting Section|Systems Operation|Testing and Adjusting|Specifications)\s*$"
)


def extract_text_from_pdf(pdf_path: str) -> list[str]:
    """Extract page-level text from a PDF using PyMuPDF (fitz)."""
    import fitz

    doc = fitz.open(pdf_path)
    return [page.get_text() for page in doc]


def clean_pdf_text(raw_pages: list[str]) -> list[str]:
    """
    Remove Perkins PDF extraction artifacts:
    - Spaced single characters: 'j o b' → 'job'
    - Running headers (RENR2696-01, page numbers, chapter headings)
    - Excess blank lines
    """
    cleaned = []
    for page in raw_pages:
        text = _SPACED_CHARS_RE.sub(lambda m: m.group(0).replace(" ", ""), page)
        text = _PERKINS_HEADER_RE.sub("", text)
        text = _PAGE_NUMBER_RE.sub("", text)
        text = _RUNNING_HEADER_RE.sub("", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        cleaned.append(text.strip())
    return cleaned


def _extract_title_after_smcs(lines: list[str], i: int) -> tuple[str, int]:
    """Given that lines[i-1] was an SMCS code, gather the entry title.

    Returns (title, next_index). Shared by the chunker and the page→section
    mapping so figure section_titles stay identical to RAG chunk titles.
    """
    title_parts: list[str] = []
    while i < len(lines) and len(title_parts) < 4:
        tl = lines[i].strip()
        if not tl:
            i += 1
            if title_parts:
                break
            continue
        if _SMCS_CODE_RE.match(tl):
            break
        if any(tl.startswith(p) for p in _BODY_STARTER_PREFIXES):
            break
        if tl and (tl[0].islower() or tl[0].isdigit() or tl.startswith(("•", "-", "�"))):
            break
        if tl.endswith(".") or tl.endswith(","):
            break
        title_parts.append(tl)
        i += 1
    return " ".join(title_parts).strip(), i


def assign_sections_to_pages(clean_pages: list[str]) -> list[str]:
    """Map each page to the troubleshooting section active on it.

    Walks pages in order, carrying the current section title forward, and
    updates it whenever an SMCS code + title is encountered (same boundary rule
    as chunk_by_troubleshooting_entry). Returns one title per input page —
    used to attach extracted figures to their parent section.
    """
    titles: list[str] = []
    current = "(front matter)"
    for page in clean_pages:
        lines = page.split("\n")
        i = 0
        while i < len(lines):
            if _SMCS_CODE_RE.match(lines[i].strip()):
                title, i = _extract_title_after_smcs(lines, i + 1)
                if title:
                    current = title
                continue
            i += 1
        titles.append(current)
    return titles


def chunk_by_troubleshooting_entry(clean_pages: list[str]) -> list[dict]:
    """
    Split manual text into one chunk per troubleshooting entry.

    The Perkins manual precedes every entry with an SMCS documentation ID
    (e.g. 'i01798135') on its own line. This is the authoritative section
    boundary — more reliable than paragraph heuristics because the PDF uses
    single newlines within content, not double newlines.

    Multi-line titles (e.g. 'Can Not Reach Top Engine\\nRPM') are joined
    with a space.

    Each returned chunk: {section_title, text, source}.
    """
    full_text = "\n".join(clean_pages)
    lines = full_text.split("\n")

    chunks: list[dict] = []
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if not _SMCS_CODE_RE.match(line):
            i += 1
            continue

        # ── Found SMCS code ─ start of a troubleshooting entry ──────────────
        i += 1
        title, i = _extract_title_after_smcs(lines, i)
        if not title:
            continue

        # Collect body: everything until the next SMCS code
        body_parts: list[str] = []
        while i < len(lines):
            if _SMCS_CODE_RE.match(lines[i].strip()):
                break
            body_parts.append(lines[i])
            i += 1

        body = "\n".join(body_parts).strip()
        if len(body) > 30:
            chunks.append(
                {
                    "section_title": title,
                    "text": f"{title}\n\n{body}",
                    "source": "Perkins 1104E/1106E Troubleshooting Manual",
                }
            )

    return chunks


def build_chroma_store(
    chunks: list[dict],
    store_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> Any:
    """Embed chunks with sentence-transformers and persist to ChromaDB."""
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    ef = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    client = chromadb.PersistentClient(path=store_dir)
    collection = client.get_or_create_collection(
        name="perkins_manual",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    existing = collection.count()
    if existing > 0:
        if existing == len(chunks):
            print(f"Store already contains {existing} chunks (matches input) — skipping ingest.")
            return collection
        print(
            f"WARNING: store has {existing} chunks but input has {len(chunks)} — "
            "store may be incomplete. Wiping and re-ingesting."
        )
        collection.delete(ids=[f"chunk_{i:04d}" for i in range(existing)])

    collection.add(
        documents=[c["text"] for c in chunks],
        metadatas=[{"section_title": c["section_title"], "source": c["source"]} for c in chunks],
        ids=[f"chunk_{i:04d}" for i in range(len(chunks))],
    )
    return collection


def clear_chroma_store(
    store_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> int:
    """Delete every document from the perkins_manual collection.

    Returns the number of chunks removed. The (now-empty) collection is kept so a
    subsequent ``ingest_pdf`` re-populates it without recreating the embedding
    function. Raises if the store/collection does not exist.
    """
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    ef = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    client = chromadb.PersistentClient(path=store_dir)
    collection = client.get_collection(name="perkins_manual", embedding_function=ef)
    removed = collection.count()
    if removed:
        ids = collection.get(include=[])["ids"]
        collection.delete(ids=ids)
    return removed


def load_chroma_store(
    store_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> Any:
    """Load an existing ChromaDB collection from disk."""
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    ef = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    client = chromadb.PersistentClient(path=store_dir)
    return client.get_collection(name="perkins_manual", embedding_function=ef)


def ingest_pdf(
    pdf_path: str,
    store_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> tuple[list[dict], Any]:
    """Full pipeline: PDF → chunks → ChromaDB. Returns (chunks, collection)."""
    raw_pages = extract_text_from_pdf(pdf_path)
    clean_pages = clean_pdf_text(raw_pages)
    chunks = chunk_by_troubleshooting_entry(clean_pages)
    collection = build_chroma_store(chunks, store_dir, embedding_model)
    return chunks, collection


if __name__ == "__main__":
    from src.data.constants import REPO_ROOT

    pdf_path = str(
        REPO_ROOT / "data" / "manual" / "Perkins Troubleshooting 1104E and 1106E Engines.pdf"
    )
    store_dir = str(REPO_ROOT / "rag_store")

    print(f"Ingesting: {pdf_path}")
    chunks, collection = ingest_pdf(pdf_path, store_dir)
    print(f"Chunks created : {len(chunks)}")
    print(f"Store location : {store_dir}")

    low_power = next(
        (
            c
            for c in chunks
            if "Low Power" in c["section_title"] or "low power" in c["section_title"].lower()
        ),
        None,
    )
    if low_power:
        print("\n--- Checkpoint 3.1: 'Low Power' chunk ---")
        print(low_power["text"][:500])
    else:
        print("\nWARNING: 'Low Power' chunk not found — check header detection")
        print("Sample chunk titles found:")
        for c in chunks[:15]:
            print(f"  {c['section_title']}")
