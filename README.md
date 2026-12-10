# Module 7 - Safe Multi-Tool AI Agent (LangChain + LangGraph)

IT helpdesk assistant with 10 tools, a LangGraph workflow, turn limits and guardrails.
Uses synthetic data and a local mock model - **no API key needed**.

## Run instructions
1. Install Python 3.10+ and open a terminal in this folder.
2. Create and activate a virtual environment
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
3. `pip install -r requirements.txt`
4. Quick check (about 5 seconds): `python run_scenarios.py`
   - Prints all scenarios and ends with `17/17 checks passed`.
   - Saves `outputs/scenario_results.txt` and `outputs/graph_diagram.png`.
5. Notebook: `jupyter notebook` -> open `Module7_Safe_Agent.ipynb` -> Kernel > Restart & Run All.

## Files
| File | Purpose |
|---|---|
| `config.py` | paths and limits (`MAX_TURNS = 4`) |
| `tools.py` | data loading + 10 `@tool` functions (Pydantic on 4) |
| `mock_model.py` | local mock tool-calling model (`get_model()` can switch to a live model) |
| `guardrails.py` | allowlist, forbidden list, input validation, injection screening |
| `graph.py` | LangGraph `StateGraph`, `ToolNode`, routing, fallback, diagram |
| `scenarios.py` / `run_scenarios.py` | the 8 required scenarios with PASS/FAIL checks |
| `Module7_Safe_Agent.ipynb` | notebook with outputs for all scenarios |
| `data/` | tickets, employees, assets, services (JSON) + 3 knowledge docs |

## Optional: live model
`pip install langchain-openai`, set `OPENAI_API_KEY` and `USE_LIVE_MODEL=1`. Never put keys in submitted files.
