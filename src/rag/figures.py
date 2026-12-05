"""
Manual figure extraction + matching — diagram support for answers.

Build the figure index + vector store (run once, like src.rag.ingest):
    python -m src.rag.figures

Extracts the embedded illustrations from the Perkins troubleshooting PDF, captures
each figure's caption + parent troubleshooting section, saves a web-served JPEG, and
builds a ChromaDB collection over the captions so figures can be matched to free-text
questions. The runtime matcher attaches *confident* figures to /ask and /diagnose
responses — same-provenance as the existing RAG text, so the diagram is grounded in
the same manual section the answer came from.

Matching is twofold (see match_figures):
  - caption semantic search  — best for free-text /ask questions
  - section-link             — figures whose parent section RAG already retrieved
A strict similarity floor (min_score) means a weak match shows *no* diagram rather
than a loosely-related one.
"""

import json
import logging
import re
import threading
from typing import Any, Optional

from src.data.constants import REPO_ROOT
from src.rag.ingest import assign_sections_to_pages, clean_pdf_text

logger = logging.getLogger("diesel_pdm.rag.figures")

# ── Paths / build constants ───────────────────────────────────────────────────
_MANUAL_PDF = REPO_ROOT / "data" / "manual" / "Perkins Troubleshooting 1104E and 1106E Engines.pdf"
_FIGURES_DIR = REPO_ROOT / "src" / "api" / "static" / "figures"
_INDEX_PATH = REPO_ROOT / "data" / "manual" / "figures_index.json"
_FIGURES_STORE_DIR = REPO_ROOT / "rag_store" / "figures"
_COLLECTION_NAME = "perkins_figures"
_EMBED_MODEL = "all-MiniLM-L6-v2"

# Extraction tuning
_MIN_W, _MIN_H = 200, 120  # skip header bars / tiny glyphs (e.g. 977x110 banners)
_MAX_WIDTH = 1000  # downscale target (repo size control)
_JPEG_QUALITY = 80

# Matching tuning
_DEFAULT_MIN_SCORE = 0.35  # strict caption-similarity floor (cosine)
_IMAGE_URL_PREFIX = "/static/figures"

_GID_RE = re.compile(r"\bg\d{6,}\b")
_ILLUS_RE = re.compile(r"Illustration\s*(\d+)")


# ══════════════════════════════════════════════════════════════════════════════
# Build-time: extraction + index + vector store
# ══════════════════════════════════════════════════════════════════════════════


def _parse_page_captions(raw_text: str) -> list[dict]:
    """Parse figure caption anchors from a page's raw text, in document order.

    Perkins lays each figure out as: a `g######` graphic-id line, then an
    `Illustration N` line, then a short caption. Returns one entry per anchor:
    {graphic_id, illustration_no, caption}.
    """
    lines = [ln.strip() for ln in raw_text.split("\n")]
    entries: list[dict] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        gid_m = _GID_RE.search(line)
        # Only treat as an anchor when the line is essentially just the graphic id.
        if gid_m and len(line) <= len(gid_m.group(0)) + 3:
            gid = gid_m.group(0)
            illus_no: Optional[int] = None
            cap_parts: list[str] = []
            j = i + 1
            while j < len(lines) and not lines[j]:
                j += 1
            if j < len(lines):
                im = _ILLUS_RE.search(lines[j])
                if im:
                    illus_no = int(im.group(1))
                    rest = lines[j][im.end() :].strip()
                    if rest:
                        cap_parts.append(rest)
                    j += 1
                    while j < len(lines) and len(cap_parts) < 3:
                        lj = lines[j]
                        if not lj or _GID_RE.search(lj) or _ILLUS_RE.search(lj):
                            break
                        cap_parts.append(lj)
                        j += 1
            caption = re.sub(r"\s+", " ", " ".join(cap_parts)).strip()
            entries.append({"graphic_id": gid, "illustration_no": illus_no, "caption": caption})
            i = max(j, i + 1)
            continue
        i += 1
    return entries


# Render at this DPI; a near-full-width figure lands around ~1000px, then we
# downscale to the width cap. Rendering the page region (rather than decoding the
# embedded image object) sidesteps CMYK/JPX/soft-mask colourspace failures and
# captures the figure exactly as printed (labels included).
_RENDER_DPI = 150
_MIN_RECT_W, _MIN_RECT_H = 90, 60  # points — drop header bars / tiny glyphs


def _render_rect_jpeg(page, rect) -> tuple[Any, bytes]:
    """Render a page sub-rectangle to a downscaled RGB JPEG. Returns (pixmap, bytes)."""
    pix = page.get_pixmap(clip=rect, dpi=_RENDER_DPI)  # RGB, no alpha
    while pix.width > _MAX_WIDTH * 2:
        pix.shrink(1)
    if pix.width > _MAX_WIDTH:
        pix.shrink(1)
    return pix, pix.tobytes(output="jpg", jpg_quality=_JPEG_QUALITY)


def extract_figures(pdf_path: str = str(_MANUAL_PDF)) -> list[dict]:
    """Extract figures from the manual PDF and write JPEGs to the static dir.

    Returns the figure index: a list of
    {graphic_id, illustration_no, caption, section_title, page, image_file}.
    """
    import fitz

    _FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for stale in _FIGURES_DIR.glob("*.jpg"):  # clean rebuild
        stale.unlink()
    doc = fitz.open(pdf_path)

    raw_pages = [page.get_text() for page in doc]
    sections = assign_sections_to_pages(clean_pdf_text(raw_pages))

    index: list[dict] = []
    seen_files: set[str] = set()
    for pno in range(doc.page_count):
        page = doc[pno]
        captions = _parse_page_captions(raw_pages[pno])

        # Image placements on this page (dedup overlapping rects), top-to-bottom.
        placed: list[tuple[float, int, Any]] = []
        seen_rects: set[tuple] = set()
        for img in page.get_images(full=True):
            xref = img[0]
            for rect in page.get_image_rects(xref):
                if rect.width < _MIN_RECT_W or rect.height < _MIN_RECT_H:
                    continue
                key = (round(rect.x0), round(rect.y0), round(rect.x1), round(rect.y1))
                if key in seen_rects:
                    continue
                seen_rects.add(key)
                placed.append((rect.y0, xref, rect))
        placed.sort(key=lambda t: t[0])

        cap_i = 0
        for _, xref, rect in placed:
            try:
                pix, data = _render_rect_jpeg(page, rect)
            except Exception as exc:  # noqa: BLE001 — never abort the whole run
                logger.warning("page %d xref %d: render failed: %s", pno + 1, xref, exc)
                continue
            if not data or pix.width < _MIN_W or pix.height < _MIN_H:
                continue

            cap = captions[cap_i] if cap_i < len(captions) else {}
            cap_i += 1
            gid = cap.get("graphic_id")
            stem = gid if gid else f"p{pno + 1:03d}_{xref}"
            fname = f"{stem}.jpg"
            if fname in seen_files:  # same graphic id reused across pages
                fname = f"{stem}_p{pno + 1:03d}.jpg"
            seen_files.add(fname)

            (_FIGURES_DIR / fname).write_bytes(data)
            index.append(
                {
                    "graphic_id": gid or "",
                    "illustration_no": cap.get("illustration_no"),
                    "caption": cap.get("caption", ""),
                    "section_title": sections[pno],
                    "page": pno + 1,
                    "image_file": fname,
                }
            )

    return index


def _searchable_text(fig: dict) -> str:
    """Embedding text for a figure: caption (primary) + parent section as context."""
    return f"{fig.get('caption', '')} {fig.get('section_title', '')}".strip()


def build_figures_store(index: list[dict], store_dir: str = str(_FIGURES_STORE_DIR)) -> Any:
    """Embed figure captions into a ChromaDB collection (skip-if-already-built)."""
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    ef = SentenceTransformerEmbeddingFunction(model_name=_EMBED_MODEL)
    client = chromadb.PersistentClient(path=store_dir)
    collection = client.get_or_create_collection(
        name=_COLLECTION_NAME, embedding_function=ef, metadata={"hnsw:space": "cosine"}
    )

    existing = collection.count()
    if existing == len(index) and existing > 0:
        print(f"Figure store already has {existing} figures (matches index) — skipping.")
        return collection
    if existing > 0:
        collection.delete(ids=[f"fig_{i:04d}" for i in range(existing)])

    collection.add(
        documents=[_searchable_text(f) for f in index],
        metadatas=[
            {
                "graphic_id": f.get("graphic_id", ""),
                "illustration_no": (
                    f.get("illustration_no") if f.get("illustration_no") is not None else -1
                ),
                "caption": f.get("caption", ""),
                "section_title": f.get("section_title", ""),
                "page": f.get("page", 0),
                "image_file": f.get("image_file", ""),
            }
            for f in index
        ],
        ids=[f"fig_{i:04d}" for i in range(len(index))],
    )
    return collection


def build(pdf_path: str = str(_MANUAL_PDF)) -> list[dict]:
    """Full build: extract figures, write index JSON, build the vector store."""
    index = extract_figures(pdf_path)
    _INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    build_figures_store(index)
    return index


# ══════════════════════════════════════════════════════════════════════════════
# Runtime: loaders + matcher
# ══════════════════════════════════════════════════════════════════════════════

_lock = threading.Lock()
_index_cache: Optional[list[dict]] = None
_store_cache: Any = None


def load_figures_index(path: str = str(_INDEX_PATH)) -> list[dict]:
    """Load (and cache) the figure metadata index."""
    global _index_cache
    with _lock:
        if _index_cache is None:
            with open(path, encoding="utf-8") as f:
                _index_cache = json.load(f)
    return _index_cache


def load_figures_store(store_dir: str = str(_FIGURES_STORE_DIR)) -> Any:
    """Load (and cache) the figure caption ChromaDB collection."""
    global _store_cache
    with _lock:
        if _store_cache is None:
            import chromadb
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            ef = SentenceTransformerEmbeddingFunction(model_name=_EMBED_MODEL)
            client = chromadb.PersistentClient(path=store_dir)
            _store_cache = client.get_collection(_COLLECTION_NAME, embedding_function=ef)
    return _store_cache


# Grammatical filler dropped when fingerprinting captions for near-dup collapse.
# Deliberately small: distinguishing words (left/right, 1104/1106, front/rear)
# must survive so genuinely different diagrams are NOT merged.
_CAPTION_STOPWORDS = frozenset(
    {"the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "is", "as"}
)


def _caption_key(caption: str) -> str:
    """Normalized caption fingerprint used to collapse near-identical figures.

    The manual reuses the same schematic across troubleshooting sections under a
    different graphic_id and a *slightly* different caption (e.g. "...pump and ECM
    power supply" vs "...pump and the ECM power supply"). Exact graphic_id dedup
    misses those, so we also compare a lowercased, punctuation-stripped,
    filler-word-dropped fingerprint. Returns "" for an empty caption so the 14
    uncaptioned figures are never collapsed into one another.
    """
    words = re.findall(r"[a-z0-9]+", caption.lower())
    return " ".join(w for w in words if w not in _CAPTION_STOPWORDS)


def _ref_from_fig(fig: dict, score: Optional[float] = None) -> dict:
    """Shape an index/metadata row into the API FigureRef dict."""
    return {
        "graphic_id": fig.get("graphic_id") or "",
        "caption": fig.get("caption") or "",
        "section_title": fig.get("section_title") or "",
        "image_url": f"{_IMAGE_URL_PREFIX}/{fig.get('image_file', '')}",
        "page": fig.get("page"),
        "score": round(float(score), 4) if score is not None else None,
    }


def figures_for_sections(
    section_titles: list[str], index: list[dict], limit: int = 2
) -> list[dict]:
    """Grounded section-link: figures whose parent section was retrieved."""
    by_section: dict[str, list[dict]] = {}
    for fig in index:
        by_section.setdefault(fig.get("section_title", ""), []).append(fig)

    out: list[dict] = []
    seen: set[str] = set()
    for st in section_titles:
        for fig in by_section.get(st, []):
            # Dedup by graphic_id so one diagram rendered on consecutive pages
            # (g######_p189, g######_p190) collapses to a single figure.
            key = fig.get("graphic_id") or fig.get("image_file", "")
            if key in seen:
                continue
            seen.add(key)
            out.append(_ref_from_fig(fig))
            if len(out) >= limit:
                return out
    return out


def search_figures(
    query: str, store: Any, k: int = 3, min_score: float = _DEFAULT_MIN_SCORE
) -> list[dict]:
    """Semantic caption search; returns only hits at/above the strict score floor."""
    res = store.query(query_texts=[query], n_results=k, include=["metadatas", "distances"])
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    out: list[dict] = []
    for meta, dist in zip(metas, dists):
        score = 1.0 - dist
        if score < min_score:
            continue
        out.append(_ref_from_fig(meta, score))
    return out


def match_figures(
    query: str,
    section_titles: list[str],
    index: list[dict],
    store: Any = None,
    limit: int = 2,
    min_score: float = _DEFAULT_MIN_SCORE,
) -> list[dict]:
    """Confident figures for an answer: caption-search first, then section-link.

    Returns at most `limit` FigureRef dicts, de-duplicated by image. Empty when
    nothing clears the strict threshold and no retrieved section has a figure.
    """
    results: list[dict] = []
    seen: set[str] = set()

    def add(ref: dict) -> None:
        # Dedup across both sources so the same diagram shows once. Collapse on
        # graphic_id (same diagram via caption-search + section-link or rendered
        # on consecutive pages) AND on a normalized-caption fingerprint (the same
        # schematic reused across sections under a different id/slightly different
        # caption). The caption key matters once limit > 1: without it raising the
        # cap surfaces near-identical revisions instead of distinct diagrams.
        keys = [ref.get("graphic_id") or ref.get("image_url", "")]
        cap_key = _caption_key(ref.get("caption", ""))
        if cap_key:
            keys.append("cap:" + cap_key)
        if any(k in seen for k in keys):
            return
        seen.update(keys)
        results.append(ref)

    if store is not None and query and query.strip():
        try:
            for ref in search_figures(query, store, k=limit * 2, min_score=min_score):
                add(ref)
        except Exception as exc:  # noqa: BLE001 — never break the response on figure search
            logger.warning("figure search failed: %s", exc)

    for ref in figures_for_sections(section_titles or [], index, limit=limit * 2):
        add(ref)

    return results[:limit]


if __name__ == "__main__":
    print(f"Manual : {_MANUAL_PDF}")
    figures = build()
    print(f"Figures extracted : {len(figures)}")
    print(f"Images written to : {_FIGURES_DIR}")
    print(f"Index written to  : {_INDEX_PATH}")
    with_caption = sum(1 for f in figures if f["caption"])
    print(f"Figures with caption text : {with_caption}/{len(figures)}")
    print("\nSample:")
    for f in figures[:8]:
        print(f"  p{f['page']:>3} | {f['section_title'][:32]:32s} | {f['caption'][:48]}")
