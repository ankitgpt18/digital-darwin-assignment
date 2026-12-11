# Section A: Multi-Agent AP Invoice Matching with MCP (Vridhi Components)

Multi-agent accounts-payable system built with Python 3.11, `mcp>=2,<3` (stdio transport), SQLite, and OpenAI-compatible LLM endpoints (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`).

---

## Architecture

- **Orchestrator (`orchestrator` in `app/agents.py`)**: Reads each case request, plans execution, detects underspecified (`needs_clarification`) or out-of-scope (`abstained`) requests, delegates tasks via structured JSON (`{"from", "to", "goal", "inputs"}`), maintains per-case `SharedCaseNotes`, enforces a strict **<= 10 LLM calls per case** cap, and synthesizes the final response + citations.
- **3 Autonomous Sub-Agents** (agents choose MCP tools dynamically via tool calling; no per-case hard-coding):
  1. `extractor_agent` -> accesses `invoice_store` MCP server (`invoice_list`, `invoice_get_text`, `vendor_search`)
  2. `matcher_agent` -> accesses `erp_db` (`po_get`, `po_lines`, `grn_by_po`, `grn_lines`) and `invoice_store`
  3. `compliance_agent` -> accesses `ap_rules` (`validate_gstin`, `check_line_tolerance`, `classify_exception`) and `invoice_store`
- **3 Stdio MCP Servers (`servers/`)**:
  - `servers/invoice_store.py`: `invoice_list`, `invoice_get_text`, `vendor_search`
  - `servers/erp_db.py`: `po_get`, `po_lines`, `grn_by_po`, `grn_lines`
  - `servers/ap_rules.py`: `validate_gstin`, `check_line_tolerance`, `classify_exception`
- **Business Rules (`E01`-`E07`)**:
  - `E01`: Unit price outside ±2% of PO unit price
  - `E02`: Invoiced quantity > GRN received quantity
  - `E03`: No GRN (or PO) found -> hold (`payable_amount_inr = 0.0`)
  - `E04`: Buyer state code is `27`; state `27` suppliers must charge `CGST + SGST`, other states must charge `IGST`
  - `E05`: Invalid GSTIN -> hold (`payable_amount_inr = 0.0`)
  - `E06`: Duplicate invoice number for the same `vendor_id` in the same `fy` -> hold (`payable_amount_inr = 0.0`)
  - `E07`: Blocked vendor (`blocked = 1`) -> hold (`payable_amount_inr = 0.0`)
  - Otherwise, per line: `min(invoiced_qty, received_qty) * min(invoiced_price, po_price) + GST`.

---

## Setup & Installation (Python 3.11)

```bash
cd section_a
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Fill in LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
```

Environment variables read by the system:
- `DATA_DB`: Path to SQLite database (defaults to `section_a/data/vridhi.db`)
- `DOCS_DIR`: Folder containing `<invoice_id>.txt` scanned documents (defaults to `section_a/data/docs`)
- `LLM_BASE_URL`: OpenAI-compatible base URL (or Ollama `http://localhost:11434/v1`)
- `LLM_API_KEY`: API key (or `ollama` for local Ollama)
- `LLM_MODEL`: Model identifier

---

## Data (`data/`)

- `data/vridhi.db`: **962 SQLite rows** across `vendors` (40), `pos` (120), `po_lines` (330), `grns` (112), `grn_lines` (309), and `invoices` (51).
- `data/docs/`: **51 scanned invoice `.txt` files** (`INV-001.txt` .. `INV-051.txt`), including mixed Hindi/English headers and OCR scan noise.
- `data/cases_eval.jsonl`: 20 test cases (clean matches, all exceptions `E01`-`E07`, missing-invoice abstentions, and ambiguous clarification cases).

To regenerate synthetic data:
```bash
python data/generate_data.py
python data/build_eval_cases.py
```

---

## Running & Testing

### 1. Batch CLI
```bash
python -m app.run --input data/cases_eval.jsonl --output out/
```
Outputs:
- `out/results.jsonl`: `case_id`, `status` (`answered` | `abstained` | `needs_clarification`), `final_answer`, `citations`
- `out/traces/<case_id>.jsonl`: per-step trace (`step`, `agent`, `event`, `tool`, `args`, `status`, `latency_ms`)

### 2. Unit Tests
```bash
make test
# or directly: python -m pytest tests/ -v
```

### 3. 20-Case Evaluation
```bash
make eval
# or directly (e.g. on Windows without make): python eval/run_eval.py
```
Saves metrics (`answer_accuracy`, `correct_abstained_answers`, `sub_agent_accuracy`, `tool_choice_accuracy`, `citation_accuracy`) to `eval/results.json`.
