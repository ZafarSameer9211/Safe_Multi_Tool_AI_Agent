"""Central settings for the Module 7 helpdesk agent."""
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_TURNS = 4            # maximum number of model turns per user request (Task 5)
RECURSION_LIMIT = 25     # LangGraph safety net (steps); lowered on purpose in the demo
MAX_INPUT_CHARS = 500    # longer user messages are rejected
