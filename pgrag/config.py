from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
QUESTIONS_PATH = ROOT / "questions" / "questions.json"
RELATIONS_PATH = ROOT / "extraction" / "relations.json"
SYNONYMS_PATH = ROOT / "eval" / "synonyms.json"
DATA_DIR = ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
GRAPH_PATH = DATA_DIR / "graph.json"
CONTEXTS_DIR = ROOT / "eval" / "contexts"
ANSWERS_DIR = ROOT / "answers"
REPORTS_DIR = ROOT / "reports"

SCHEMES = ("bm25", "graph", "hybrid")
TOP_K = 6
HOPS = 2
MAX_CHUNK_CHARS = 400
