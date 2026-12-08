r"""
Kerala Govt Orders - hybrid RAG chatbot (Streamlit + Ollama).

Everything is configured through environment variables or Streamlit secrets (all optional):

  Paths
    GO_PDF_DIR           uploaded / source PDFs   (default data/govt_orders)
    GO_WORKING_DIR       OCR output (page text)   (default data/pipeline_output)
    GO_VECTOR_DB_DIR     Chroma database          (default data/chroma_db_hybrid)
    TESSERACT_CMD        tesseract executable     (default: system PATH)
    POPPLER_PATH         poppler "bin" folder     (default: system PATH)

  Models
    GO_LLM_MODEL         Ollama chat model               (default gemma3:4b)
    GO_EMBEDDING_MODEL   Ollama embedding model          (default bge-m3)
    OLLAMA_BASE_URL      e.g. http://localhost:11434
    GO_NUM_CTX           context window                  (default 4096)
    GO_NUM_PREDICT       max answer tokens               (default 512)
    GO_KEEP_ALIVE        keep model loaded               (default 1h)

  Behaviour
    GO_PUBLIC_DEMO=1     hide upload / maintenance controls
    GO_DEMO_PASSWORD     if set, ask for this password before showing the app
    GO_REWRITE=1|0       rewrite follow-up questions only on explicit reference (default 1)
    GO_OCR_PREPROCESS=1|0  grayscale/denoise/binarize before OCR (default 1)
    GO_SAVE_IMAGES=1|0   also save page PNGs (default 0)
    GO_CHUNK_SIZE / GO_CHUNK_OVERLAP / GO_BM25_TOP_K / GO_VECTOR_TOP_K / GO_FINAL_TOP_K
"""

import hmac
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import streamlit as st
import pytesseract
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image, ImageOps

try:  # optional, improves OCR on noisy scans
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None
    np = None

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import OllamaEmbeddings, OllamaLLM

try:
    from langchain_chroma import Chroma
except ImportError:  # fall back to the deprecated location
    from langchain_community.vectorstores import Chroma


# =========================================================
# CONFIGURATION
# =========================================================

def load_secrets_into_env() -> None:
    """Expose Streamlit secrets via os.environ when env vars are not already set."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and key not in os.environ:
                os.environ[str(key)] = str(value)
    except Exception:
        pass


load_secrets_into_env()


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


PDF_INPUT_DIR = Path(os.getenv("GO_PDF_DIR", "data/govt_orders"))
WORKING_DIR = Path(os.getenv("GO_WORKING_DIR", "data/pipeline_output"))
VECTOR_DB_DIR = Path(os.getenv("GO_VECTOR_DB_DIR", "data/chroma_db_hybrid"))
TRACKER_FILE = WORKING_DIR / "processed_files.json"

COLLECTION_NAME = "kerala_government_orders"

EMBEDDING_MODEL = os.getenv("GO_EMBEDDING_MODEL", "bge-m3")
LLM_MODEL = os.getenv("GO_LLM_MODEL", "gemma3:4b")
OLLAMA_BASE_URL = (os.getenv("OLLAMA_BASE_URL") or "").strip() or None
NUM_CTX = env_int("GO_NUM_CTX", 4096)
NUM_PREDICT = env_int("GO_NUM_PREDICT", 512)
KEEP_ALIVE = os.getenv("GO_KEEP_ALIVE", "1h")

MODEL_CHOICES = list(
    dict.fromkeys(
        [
            LLM_MODEL,
            "hf.co/VishnuPJ/MalayaLLM_Gemma_7B_Instruct_V1_GGUF:Q4_K_M",
            "gemma2:9b",
            "gemma3:4b",
            "gemma3:12b",
        ]
    )
)

CHUNK_SIZE = env_int("GO_CHUNK_SIZE", 800)
CHUNK_OVERLAP = env_int("GO_CHUNK_OVERLAP", 120)
BM25_TOP_K = env_int("GO_BM25_TOP_K", 6)
VECTOR_TOP_K = env_int("GO_VECTOR_TOP_K", 6)
FINAL_TOP_K = env_int("GO_FINAL_TOP_K", 3)
ID_TOP_K = 4            # max chunks pulled in by an exact GO-number match
ID_WEIGHT = 2.0         # how strongly an exact GO-number match is boosted
MIN_RRF_SCORE = env_float("GO_MIN_RRF", 0.0)  # 0 = no score threshold (see notes)

PUBLIC_DEMO = env_bool("GO_PUBLIC_DEMO", False)
DEMO_PASSWORD = os.getenv("GO_DEMO_PASSWORD", "")
REWRITE_FOLLOWUPS = env_bool("GO_REWRITE", True)

OCR_LANG = os.getenv("GO_OCR_LANG", "mal+eng")
OCR_DPI = env_int("GO_OCR_DPI", 300)
OCR_PREPROCESS = env_bool("GO_OCR_PREPROCESS", True)
SAVE_PAGE_IMAGES = env_bool("GO_SAVE_IMAGES", False)


TESSERACT_CMD = (os.getenv("TESSERACT_CMD") or "").strip()
POPPLER_PATH = (os.getenv("POPPLER_PATH") or "").strip() or None
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


# =========================================================
# GO NUMBER / IDENTIFIER HELPERS
# =========================================================

# e.g. "G.O.(Rt) No.1234/2024/LSGD", "GO(P) No. 56/2023/Fin"
GO_REF_RE = re.compile(
    r"G\.?\s*O\.?\s*\(\s*[A-Za-z]{1,4}\s*\)\s*(?:No\.?|\u0d28\u0d02\.?)?\s*\d+\s*/\s*\d{2,4}"
    r"(?:\s*/\s*[A-Za-z][A-Za-z.\-&]*)?",
    re.IGNORECASE,
)

# e.g. "1234/2024" or "1234/2024/LSGD" - but not dates like 12/05/2024
ID_RE = re.compile(
    r"(?<![\d/])\d{1,6}\s*/\s*\d{2,4}(?!\s*/\s*\d)(?:\s*/\s*[A-Za-z][A-Za-z.\-&]*)?"
)

# Explicit back-reference cues in English and Malayalam
EXPLICIT_REF_RE = re.compile(
    r"\b("
    r"it|its|that\s+(?:order|go|g\.o\.|letter|rule|notification|erratum|one|case|query|question)|"
    r"this\s+(?:order|go|g\.o\.|letter|rule|notification|erratum|one|case)|"
    r"the\s+(?:previous|above|earlier|same|mentioned|last)\s+(?:order|go|g\.o\.|query|question|one|case)|"
    r"from\s+(?:that|it|above|previous)|referring\s+to"
    r")\b|"
    r"("
    r"അതിന്റെ|അതിലെ|അതിൽ|അതിന്|അതിനായി|ആ\s*ഉത്തരവ്|ആ\s*കത്ത്|ആ\s*ചട്ടം|ആ\s*വിജ്ഞാപനം|"
    r"മേൽപ്പറഞ്ഞ|മുമ്പത്തെ|മുൻപത്തെ|നേരത്തെ\s*പറഞ്ഞ|അതേ\s*ഉത്തരവ്|അതേ\s*കാര്യം"
    r")",
    re.IGNORECASE,
)


def normalize_id(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def extract_main_go(text: str) -> str:
    match = GO_REF_RE.search(text or "")
    return re.sub(r"\s+", " ", match.group(0)).strip() if match else ""


# =========================================================
# TRACKER (which PDFs are already indexed)
# =========================================================

def load_processed_tracker() -> set:
    if TRACKER_FILE.exists():
        try:
            with open(TRACKER_FILE, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def save_processed_tracker(processed_set: set) -> None:
    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRACKER_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(processed_set), f, indent=2)


# =========================================================
# OCR
# =========================================================

def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Grayscale (+ denoise and binarize when OpenCV is installed)."""
    gray = ImageOps.grayscale(img)
    if cv2 is not None and np is not None:
        arr = np.array(gray)
        arr = cv2.medianBlur(arr, 3)
        _, arr = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return Image.fromarray(arr)
    return ImageOps.autocontrast(gray)


def ocr_pdf_to_documents(pdf_path: Path, progress_cb=None) -> list:
    """OCR one PDF page by page (low memory, resumable) and return page Documents."""
    pdf_name = pdf_path.stem
    pdf_out_dir = WORKING_DIR / pdf_name
    text_dir = pdf_out_dir / "text"
    images_dir = pdf_out_dir / "images"
    text_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_PAGE_IMAGES:
        images_dir.mkdir(parents=True, exist_ok=True)

    poppler_kw = {"poppler_path": POPPLER_PATH} if POPPLER_PATH else {}
    info = pdfinfo_from_path(str(pdf_path), **poppler_kw)
    total_pages = int(info["Pages"])
    pages_text = {}

    for idx in range(1, total_pages + 1):
        txt_path = text_dir / f"page_{idx:02d}.txt"

        if txt_path.exists() and txt_path.stat().st_size > 0:
            text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        else:
            page_images = convert_from_path(
                str(pdf_path),
                dpi=OCR_DPI,
                first_page=idx,
                last_page=idx,
                **poppler_kw,
            )
            img = page_images[0]
            if SAVE_PAGE_IMAGES:
                img.save(images_dir / f"page_{idx:02d}.png", "PNG")
            ocr_img = preprocess_for_ocr(img) if OCR_PREPROCESS else img
            text = pytesseract.image_to_string(ocr_img, lang=OCR_LANG).strip()
            txt_path.write_text(text, encoding="utf-8")

        pages_text[idx] = text
        if progress_cb:
            progress_cb(idx, total_pages)

    main_go = ""
    for idx in sorted(pages_text):
        main_go = extract_main_go(pages_text[idx])
        if main_go:
            break

    documents = []
    for idx in sorted(pages_text):
        text = pages_text[idx]
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": f"{pdf_name}/text/page_{idx:02d}.txt",
                        "pdf_name": pdf_name,
                        "page": idx,
                        "go_number": main_go,
                    },
                )
            )
    return documents


def load_page_documents() -> list:
    """Load every OCR'd page text file from disk as Documents (with GO number metadata)."""
    if not WORKING_DIR.exists():
        return []
    by_pdf = defaultdict(list)
    for txt_path in sorted(WORKING_DIR.rglob("*.txt")):
        text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        rel = txt_path.relative_to(WORKING_DIR)
        parts = rel.parts
        pdf_name = parts[0] if len(parts) > 1 else txt_path.stem
        match = re.search(r"page[_ -]?(\d+)", txt_path.stem, re.IGNORECASE)
        page = int(match.group(1)) if match else 0
        by_pdf[pdf_name].append((page, rel.as_posix(), text))

    documents = []
    for pdf_name, pages in by_pdf.items():
        pages.sort(key=lambda p: p[0])
        main_go = ""
        for _, _, text in pages:
            main_go = extract_main_go(text)
            if main_go:
                break
        for page, rel_path, text in pages:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": rel_path,
                        "pdf_name": pdf_name,
                        "page": page,
                        "go_number": main_go,
                    },
                )
            )
    return documents


# =========================================================
# VECTOR STORE + BM25
# =========================================================

def make_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "\u0964 ", " ", ""],
        add_start_index=True,
    )


@st.cache_resource
def get_vectorstore():
    kwargs = {"model": EMBEDDING_MODEL}
    if OLLAMA_BASE_URL:
        kwargs["base_url"] = OLLAMA_BASE_URL
    embeddings = OllamaEmbeddings(**kwargs)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_DIR),
    )


def add_chunks_in_batches(vectorstore, chunks, batch_size=32, progress_cb=None) -> int:
    total = len(chunks)
    for start in range(0, total, batch_size):
        vectorstore.add_documents(chunks[start:start + batch_size])
        if progress_cb:
            progress_cb(min(start + batch_size, total), total)
    return total


def clear_vectorstore(vectorstore) -> None:
    while True:
        ids = vectorstore.get(limit=1000).get("ids", [])
        if not ids:
            break
        vectorstore.delete(ids=ids)


def bm25_tokenizer(text: str) -> list:
    return re.findall(r"[\u0D00-\u0D7F\w]+", text.lower())


def build_bm25_retriever():
    documents = load_page_documents()
    if not documents:
        return None
    chunks = make_splitter().split_documents(documents)
    retriever = BM25Retriever.from_documents(chunks, preprocess_func=bm25_tokenizer)
    retriever.k = BM25_TOP_K
    return retriever


def index_pdf(pdf_path: Path, vectorstore, ocr_cb=None, embed_cb=None) -> int:
    """OCR + chunk + embed one PDF. Marked as processed ONLY after indexing succeeds."""
    documents = ocr_pdf_to_documents(pdf_path, progress_cb=ocr_cb)
    if not documents:
        return 0

    try:
        vectorstore._collection.delete(where={"pdf_name": pdf_path.stem})
    except Exception:
        pass

    chunks = make_splitter().split_documents(documents)
    add_chunks_in_batches(vectorstore, chunks, progress_cb=embed_cb)

    processed = load_processed_tracker()
    processed.add(pdf_path.name)
    save_processed_tracker(processed)
    return len(chunks)


def rebuild_index_from_ocr_text(vectorstore, progress_cb=None) -> int:
    """Re-chunk and re-embed everything from existing OCR text (no OCR needed)."""
    documents = load_page_documents()
    if not documents:
        return 0
    chunks = make_splitter().split_documents(documents)
    clear_vectorstore(vectorstore)
    add_chunks_in_batches(vectorstore, chunks, progress_cb=progress_cb)
    return len(chunks)


# =========================================================
# RETRIEVAL
# =========================================================

def document_key(doc):
    return (
        doc.metadata.get("source", "unknown"),
        doc.metadata.get("page", ""),
        doc.page_content.strip(),
    )


def find_id_matches(query: str, bm25_retriever) -> list:
    """Chunks that contain (or belong to the order with) a GO number written in the query."""
    if bm25_retriever is None:
        return []
    ids = {normalize_id(m.group(0)) for m in ID_RE.finditer(query)}
    if not ids:
        return []

    main_order, mentions = [], []
    for doc in bm25_retriever.docs:
        go_norm = normalize_id(doc.metadata.get("go_number", ""))
        if go_norm and any(i in go_norm for i in ids):
            main_order.append(doc)
        elif any(i in normalize_id(doc.page_content) for i in ids):
            mentions.append(doc)
    return (main_order + mentions)[:ID_TOP_K]


def hybrid_search(query, bm25_retriever, vectorstore):
    vector_docs = vectorstore.similarity_search(query, k=VECTOR_TOP_K)
    keyword_docs = bm25_retriever.invoke(query) if bm25_retriever else []
    id_docs = find_id_matches(query, bm25_retriever)

    rrf_constant = 60
    scores = defaultdict(float)
    unique_docs = {}

    for weight, ranked_docs in ((1.0, vector_docs), (1.0, keyword_docs), (ID_WEIGHT, id_docs)):
        for rank, doc in enumerate(ranked_docs, start=1):
            key = document_key(doc)
            scores[key] += weight / (rrf_constant + rank)
            unique_docs[key] = doc

    ranked_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    if MIN_RRF_SCORE > 0:
        ranked_keys = [k for k in ranked_keys if scores[k] >= MIN_RRF_SCORE]
    return [unique_docs[k] for k in ranked_keys[:FINAL_TOP_K]]


def source_label(doc) -> str:
    pdf_name = doc.metadata.get("pdf_name") or doc.metadata.get("source", "Unknown")
    page = doc.metadata.get("page")
    go_number = doc.metadata.get("go_number", "")
    label = f"{pdf_name}"
    if page:
        label += f" | Page {page}"
    if go_number:
        label += f" | {go_number}"
    return label


def format_docs(docs) -> str:
    sections = []
    for doc in docs:
        header = f"Source file: {doc.metadata.get('pdf_name', doc.metadata.get('source', 'Unknown'))}"
        page = doc.metadata.get("page")
        if page:
            header += f" | Page: {page}"
        go_number = doc.metadata.get("go_number", "")
        if go_number:
            header += f" | Main order of this file: {go_number}"
        sections.append(f"[{header}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


# =========================================================
# LLM CHAINS
# =========================================================

@st.cache_resource
def get_llm(model_name: str):
    kwargs = {
        "model": model_name,
        "temperature": 0,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT,
        "keep_alive": KEEP_ALIVE,
    }
    if OLLAMA_BASE_URL:
        kwargs["base_url"] = OLLAMA_BASE_URL
    return OllamaLLM(**kwargs)


@st.cache_resource
def get_answer_chain(model_name: str):
    prompt = ChatPromptTemplate.from_template(
        """
You are a precise assistant for Kerala Government Orders and official government documents.

Answer using ONLY the OCR context provided below.

RULES:
1. Preserve GO numbers, order numbers, dates, file numbers, department names and identifiers exactly as written.
2. Pay special attention to references such as Read 1, Read 2, GO(Rt) No., GO(P) No. and dates.
3. Distinguish the main order from orders mentioned under Read 1, Read 2 or other reference sections.
4. When asked for a reference, identify the referenced order number and date if those details appear in the context.
5. Never guess missing digits, dates or identifiers.
6. If the retrieved context does not establish the answer, say that you could not find sufficient information in the retrieved OCR passages.
7. Answer strictly in the language of the QUESTION (if the question is in Malayalam, write the answer in Malayalam; if the question is in English, write the answer in English). Preserve official identifiers in their original form.
8. Mention which source file and page your answer comes from.

OCR CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    )
    return prompt | get_llm(model_name) | StrOutputParser()


@st.cache_resource
def get_rewrite_chain(model_name: str):
    prompt = ChatPromptTemplate.from_template(
        """You resolve explicit back-references in a bilingual (Malayalam + English) Government Orders search query.

Rules:
1. Keep the EXACT SAME LANGUAGE as "Current question" (Malayalam or English). Never translate it.
2. Use "Previous user question" ONLY to fill in the missing subject/GO/topic that "Current question" explicitly refers to.
3. Keep all GO numbers, dates, file numbers, and names exact.
4. Output ONLY the standalone query—no explanations, no quotes.

Previous user question: {prev_question}
Current question: {question}

Standalone query:"""
    )
    return prompt | get_llm(model_name) | StrOutputParser()


def rewrite_question(question: str, history: list, rewrite_chain) -> str:
    cleaned = (question or "").strip()
    if not REWRITE_FOLLOWUPS or not history or not cleaned:
        return cleaned

    # Keep each question independent unless the user explicitly refers back.
    if not EXPLICIT_REF_RE.search(cleaned):
        return cleaned

    prev_user_msgs = [
        m["content"].strip()
        for m in history
        if m.get("role") == "user" and m.get("content", "").strip()
    ]
    if not prev_user_msgs:
        return cleaned

    prev_question = prev_user_msgs[-1][:400]
    try:
        output = rewrite_chain.invoke(
            {"prev_question": prev_question, "question": cleaned}
        )
    except Exception:
        return cleaned

    lines = [ln.strip() for ln in output.strip().splitlines() if ln.strip()]
    if not lines:
        return cleaned
    rewritten = lines[0].strip('"\u201c\u201d ')
    if not rewritten or len(rewritten) > max(400, 3 * len(cleaned)):
        return cleaned
    return rewritten


# =========================================================
# UI HELPERS
# =========================================================

def check_password() -> None:
    if not DEMO_PASSWORD or st.session_state.get("authed"):
        return
    st.title("\U0001F4DC Kerala Govt Orders Chatbot")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered, DEMO_PASSWORD):
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


def refresh_bm25() -> None:
    st.session_state.bm25_retriever = build_bm25_retriever()


def pending_folder_pdfs() -> list:
    if not PDF_INPUT_DIR.exists():
        return []
    done = load_processed_tracker()
    return [
        p for p in sorted(PDF_INPUT_DIR.iterdir())
        if p.is_file() and p.suffix.lower() == ".pdf" and p.name not in done
    ]


def run_indexing(pdf_paths: list, vectorstore) -> None:
    total_chunks = 0
    for pdf_path in pdf_paths:
        bar = st.progress(0.0, text=f"OCR: {pdf_path.name}")

        def ocr_cb(done, total, _name=pdf_path.name, _bar=bar):
            _bar.progress(0.7 * done / total, text=f"OCR {_name}: page {done}/{total}")

        def embed_cb(done, total, _name=pdf_path.name, _bar=bar):
            _bar.progress(0.7 + 0.3 * done / total, text=f"Embedding {_name}: {done}/{total} chunks")

        try:
            added = index_pdf(pdf_path, vectorstore, ocr_cb=ocr_cb, embed_cb=embed_cb)
        except Exception as exc:
            st.error(f"Failed on `{pdf_path.name}`: {exc}")
        else:
            if added:
                total_chunks += added
                st.success(f"Added `{pdf_path.name}` ({added} chunks).")
            else:
                st.warning(f"No text found in `{pdf_path.name}`; it was not marked as processed.")
        finally:
            bar.empty()

    if total_chunks:
        with st.spinner("Rebuilding keyword index..."):
            refresh_bm25()
        st.success("Index refreshed.")


# =========================================================
# STREAMLIT APP
# =========================================================

st.set_page_config(page_title="Kerala Govt Orders Chatbot", page_icon="\U0001F4DC", layout="wide")
check_password()

st.title("\U0001F4DC Kerala Govt Orders - Hybrid RAG Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

vectorstore = get_vectorstore()

if "bm25_retriever" not in st.session_state:
    refresh_bm25()

# ---------------- Sidebar ----------------
with st.sidebar:
    active_model = st.selectbox("Active chat model", MODEL_CHOICES, index=0)
    custom_model = st.text_input("Or custom Ollama model tag", value="")
    if custom_model.strip():
        active_model = custom_model.strip()

    st.markdown("---")

    if not PUBLIC_DEMO:
        st.header("\U0001F4C4 Document management")

        uploaded_files = st.file_uploader(
            "Upload Government Orders (PDF)", type=["pdf"], accept_multiple_files=True
        )
        if uploaded_files and st.button("Process uploaded PDFs", type="primary"):
            tracker = load_processed_tracker()
            PDF_INPUT_DIR.mkdir(parents=True, exist_ok=True)
            to_index = []
            for uploaded in uploaded_files:
                safe_name = Path(uploaded.name).name
                if safe_name in tracker:
                    st.warning(f"Skipped `{safe_name}` (already processed).")
                    continue
                dest = PDF_INPUT_DIR / safe_name
                dest.write_bytes(uploaded.getbuffer())
                to_index.append(dest)
            run_indexing(to_index, vectorstore)

        pending = pending_folder_pdfs()
        if pending:
            st.caption(f"{len(pending)} PDF(s) in the folder are not indexed yet.")
            if st.button("Index PDFs already in folder"):
                run_indexing(pending, vectorstore)

        with st.expander("Maintenance"):
            st.caption(
                "Re-chunks and re-embeds all existing OCR text (no OCR). "
                "Use after changing chunk size or embedding model."
            )
            confirm = st.checkbox("I understand this re-embeds everything")
            if st.button("Rebuild vector index", disabled=not confirm):
                bar = st.progress(0.0, text="Rebuilding...")
                count = rebuild_index_from_ocr_text(
                    vectorstore,
                    progress_cb=lambda d, t: bar.progress(d / t, text=f"Embedding {d}/{t} chunks"),
                )
                bar.empty()
                if count == 0:
                    st.warning(
                        "No OCR text files (*.txt) found in the working folder, so nothing "
                        f"was changed:\n\n`{WORKING_DIR.resolve()}`\n\n"
                        "Set GO_WORKING_DIR to the folder that contains your OCR output "
                        "and restart the app."
                    )
                else:
                    refresh_bm25()
                    st.success(f"Rebuilt index with {count} chunks.")

        st.markdown("---")

    st.subheader("\U0001F4CA System stats")
    try:
        st.write(f"**Vector chunks:** {vectorstore._collection.count()}")
    except Exception:
        st.write("**Vector chunks:** unavailable")
    st.write(f"**Processed PDFs:** {len(load_processed_tracker())}")
    st.caption(f"Model: {active_model}")
    if not PUBLIC_DEMO:
        st.caption(f"OCR text folder: {WORKING_DIR.resolve()}")
        st.caption(f"Vector DB folder: {VECTOR_DB_DIR.resolve()}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

answer_chain = get_answer_chain(active_model)
rewrite_chain = get_rewrite_chain(active_model)

# ---------------- Chat ----------------
st.subheader("\U0001F4AC Chat with Government Orders")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("searched_as"):
            st.caption(f"Searched as: {message['searched_as']}")
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for src in message["sources"]:
                    st.markdown(f"- {src}")

if prompt := st.chat_input("Ask a question about government orders..."):
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        standalone = prompt
        retrieved_docs = []
        error_message = None

        try:
            with st.spinner("Searching documents..."):
                standalone = rewrite_question(prompt, history, rewrite_chain)
                retrieved_docs = hybrid_search(
                    standalone, st.session_state.bm25_retriever, vectorstore
                )
        except Exception as exc:
            error_message = (
                f"Retrieval failed: {exc}. Check that Ollama is running and the "
                f"`{EMBEDDING_MODEL}` model is pulled."
            )

        if error_message:
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "sources": []}
            )
        elif not retrieved_docs:
            response = "No relevant passages were retrieved for this question."
            st.markdown(response)
            st.session_state.messages.append(
                {"role": "assistant", "content": response, "sources": []}
            )
        else:
            searched_as = standalone if standalone != prompt else ""
            if searched_as:
                st.caption(f"Searched as: {searched_as}")

            context = format_docs(retrieved_docs)
            try:
                response = st.write_stream(
                    answer_chain.stream({"context": context, "question": standalone})
                )
            except Exception as exc:
                response = (
                    f"The model failed to answer: {exc}. Check that Ollama is running "
                    f"and `{active_model}` is pulled."
                )
                st.error(response)

            sources = []
            for doc in retrieved_docs:
                label = source_label(doc)
                if label not in sources:
                    sources.append(label)

            with st.expander("Retrieved sources"):
                for src in sources:
                    st.markdown(f"- {src}")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response,
                    "sources": sources,
                    "searched_as": searched_as,
                }
            )