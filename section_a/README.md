# Section A — Multi-agent invoice matching with MCP (Vridhi Components)

An orchestrator and three sub-agents match each supplier invoice with its purchase order (PO) and
goods-receipt notes (GRN), check the GST details, list exception codes and work out the amount to pay.
All data access and all rule checks go through three MCP servers (Python `mcp` 2.3.0, stdio). The
system asks a question when a request is unclear, and abstains (with a reason) when the answer is not
available.

## Install (Python 3.11)

```bash
cd section_a
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # exact versions
cp .env.example .env                     # then fill in LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
```

## Run, test, evaluate

```bash
python -m app.run --input data/cases.jsonl --output out/   # -> out/results.jsonl, out/traces/<case_id>.jsonl
make test           # 27 tests: rules, the 3 MCP servers over stdio, end-to-end + failure handling
make eval           # runs the 20 cases with YOUR configured LLM -> eval/results.json
make eval-offline   # same pipeline with a scripted test-double LLM -> eval/results_test_double.json
```

Environment: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (any OpenAI-compatible service or Ollama),
`DATA_DB` (SQLite path, default `data/erp.db`), `DOCS_DIR` (invoice texts, default `data/docs`).
Optional: `LLM_TOOL_MODE=auto|native|json` (default `auto`: native tool calls, and a switch to a JSON
tool protocol if the provider rejects `tools`), `LLM_REASONING_EFFORT` (e.g. `low` for thinking models
such as Gemini 3), `LLM_TIMEOUT_S` (default 120 s per call).

### Hosted model (fastest: a few minutes for all 20 cases)

```bash
export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export LLM_API_KEY=<Gemini API key from aistudio.google.com/apikey>
export LLM_MODEL=gemini-3.1-flash-lite LLM_REASONING_EFFORT=low
make eval
```

### Local model on macOS (Ollama)

```bash
brew install ollama
OLLAMA_CONTEXT_LENGTH=16384 ollama serve        # keep this terminal open (the default context is too small)
ollama pull qwen2.5:7b-instruct                 # in a second terminal; tool calling works well
export LLM_BASE_URL=http://localhost:11434/v1 LLM_API_KEY=ollama LLM_MODEL=qwen2.5:7b-instruct
make eval
```

## Architecture

```
cases.jsonl ─► app.run ─► Orchestrator ──(1 LLM call: plan)──┐
                              │  JSON hand-offs {from,to,goal,inputs} + shared CaseNotes
          ┌───────────────────┼───────────────────────────┐
   extractor_agent      matcher_agent              compliance_agent
   (LLM picks tools)    (LLM picks tools)          (LLM picks tools)
          │ stdio             │ stdio                     │ stdio
   MCP invoice_store     MCP erp_db                  MCP ap_rules
   invoice_list          po_get  po_lines            validate_gstin
   invoice_get_text      grn_by_po  grn_lines        check_line_tolerance
   vendor_search                                     classify_exception
          └──── SQLite (DATA_DB) + <invoice_id>.txt (DOCS_DIR) ────┘
```

| Part | What it does |
|---|---|
| `app/agents/orchestrator.py` | One LLM call reads the request and returns a JSON plan (intent, clear or not, invoice id / number / vendor hints, whether the invoice text is pasted in). Asks a question if nothing identifies an invoice; abstains on out-of-scope requests. Delegates extractor → matcher → compliance with JSON hand-offs and combines the results into the final answer, note and citations. |
| `extractor_agent` | LLM tool loop over `invoice_store`: finds the invoice (by id, by vendor + number, or from pasted text), the vendor master record and the duplicate count. `invoice_get_text` returns all of this in one call; `vendor_search` and `invoice_list` are used when only a vendor name or invoice number is known. Then one LLM call reads header fields and lines from the messy text (Hindi/English labels). |
| `matcher_agent` | LLM tool loop over `erp_db`: `po_get` returns the PO header and lines, `grn_by_po` every GRN with its received lines (`po_lines` and `grn_lines` remain for finer lookups). Invoice lines are matched to PO lines by line number and item-name similarity; received quantity is summed over all GRNs. |
| `compliance_agent` | LLM tool loop over `ap_rules`: GSTIN check, per-line tolerance, then `classify_exception` returns codes, hold flag, match status, required tax type and payable amount. |
| `servers/*.py` | The three MCP servers. `servers/rules.py` holds the business rules as pure functions; `servers/gstin.py` the GSTIN check (pattern, state code, mod-36 checksum). |
| `app/mcp_hub.py` | Starts the servers over stdio, routes tool calls, retries failed calls (2 retries, server restart on transport errors, 30 s timeout). |
| `app/llm.py` | OpenAI-compatible client, per-case budget of **10 LLM calls** (every attempt counts), native or JSON tool protocol, strips `<think>` blocks. |
| `app/trace.py` | `out/traces/<case_id>.jsonl`, one line per step: `step, agent, event, tool, args, status, latency_ms` (+ extra detail). Events: `plan` (every LLM decision), `delegate`, `tool_call`, `tool_result`, `final`, `error`. |
| `app/notes.py` | Shared case notes (all hand-off messages, facts, citations) saved to `out/notes/<case_id>.json`. |

**How tool choice works.** Each sub-agent only sees its own server's tools, with their descriptions
and JSON schemas, and the LLM decides which to call, in what order and with which IDs. Nothing maps
a case to a tool. An agent stops as soon as its deliverable is complete (for example the matcher
stops once it has the PO, its lines, every GRN and their lines), so no LLM call is spent on a summary.
After every tool round that leaves the step unfinished, the agent tells the model the concrete next
call (e.g. `call grn_by_po(po_id="PO-2026-0014")`) at no extra LLM cost; if the model stops early it is
reminded up to twice. If it still cannot finish, the agent abstains with that reason. This was added
after a run with a 7B local model, which read the invoice but did not chain the follow-up calls.

**Grounded arguments.** For the compliance tools, numbers already in the shared notes (quantities,
prices, GST rates, flags) are copied into the tool arguments instead of trusting the model to re-type
them; every such change is logged in the trace as `status: "grounded"`. The model still decides
which rule tools to call. All money and code decisions come from `ap_rules`, never from LLM arithmetic.

**Verifying the extraction.** After the LLM reads the invoice, simple text checks verify it: which
tax heads are printed (CGST/SGST vs IGST), CGST-half vs total GST rate, the supplier GSTIN (the
buyer's GSTIN is also printed), a missing PO number found after a PO label, and qty × rate = amount
(a mismatch triggers one repair call if the budget allows). Corrections are stored in the notes.

**LLM budget.** Typical answered case: 1 (plan) + 2 (extractor: get invoice; read fields) + 1–2
(matcher) + 1–2 (compliance) = 5–7 calls. Even a model that makes only one tool call per reply, and
one that stops after every tool result unless told the next step, finish within 9–10 calls (tested
with the `single` and `lazy` test-double modes). The budget is a hard cap: if it runs out, the case is
abstained with that reason.

## Business rules and how I read them

| Code | Rule | Notes on interpretation |
|---|---|---|
| E01 | unit price outside ±2% of PO price | both directions; exactly 2.00% passes. A billed line that is not on the PO gets E01 + E02 |
| E02 | invoiced qty > received qty | received = sum over **all** GRNs of the PO for that PO line |
| E03 | no GRN found | also when the PO itself is not found, or the invoice prints no PO number |
| E04 | state 27 suppliers must charge CGST+SGST, others IGST | supplier state = `vendors.state_code`; the charged type is read from the invoice |
| E05 | invalid GSTIN | the supplier GSTIN printed on the invoice: 15-char pattern, valid state code, mod-36 checksum |
| E06 | same invoice no. twice for one vendor in one FY | invoice numbers compared ignoring case/spaces/punctuation; **every** copy is flagged |
| E07 | blocked vendor | `vendors.blocked = 1` |

Amount to pay: 0 if E03, E05, E06 or E07. Otherwise, per line,
min(invoiced qty, received qty) × min(invoiced price, PO price) × (1 + GST rate of that line),
summed, then rounded half-up to 2 decimals. GST rate = CGST% + SGST% or IGST% (per line if printed).

Output fields: `match_status` = `not_matched` if E03, `partial` if any E01/E02, otherwise `matched`.
`tax_type` = the tax type the **rules require** for the supplier (an invoice charging the wrong one
has E04, and the note says what was charged). `citations` = invoice ID, PO ID and GRN IDs used.
Non-answered rows keep the same `final_answer` keys (null values), with the reason or question in
`exception_note`; clarification rows also have `final_answer.question`. Rows have extra keys
`reason` / `question` and `llm_calls`.

**Asks a question** when no invoice, invoice number or vendor is given, when several vendors match a
name, or when a vendor has several invoices and none is specified. **Abstains** when the invoice is not
in the register, has no document, the scan has no readable lines, a tool keeps failing after retries,
the LLM is unavailable or the 10-call budget runs out, or the request is out of scope.

## Data (`data/`)

`python data/generate_data.py` (deterministic, seed 20261212) creates:

* `erp.db` — **1,365 rows**: vendors 40, pos 150, po_lines 507, grns 138, grn_lines 464, invoices 66
  (exact schema from the brief; `blocked` 0/1, `fy` like `2026-27`).
* `docs/<invoice_id>.txt` — **40 scanned-style invoice texts** in three layouts (English; Hindi +
  English labels; boxed table with per-line GST%), with OCR errors in labels (0/O, 1/l, 5/S), stray
  characters, mixed date and number formats (`1,250.00`), and the buyer's GSTIN printed next to the
  supplier's. One is deliberately unreadable; one register entry has no document.
* `cases.jsonl` — the **20 test cases** with expected answers (14 answerable covering every code
  E01–E07, split GRNs, mixed 18%/28% GST, a Hindi request, lookup by vendor + invoice number, and a
  pasted invoice; 3 that cannot be answered; 3 unclear). `cases_input_only.jsonl` is the same without
  answers. `ground_truth.json` has the expected outcome for every document.

Expected answers come from the scenario definitions in the generator plus a separate Decimal
re-statement of the rules (with an assert that the designed codes match), not from `ap_rules`, so the
eval is not grading the rules engine against itself. All 39 readable documents are processed
correctly end-to-end with the test-double LLM.

## Evaluation (`make eval` → `eval/results.json`)

| Metric | Definition |
|---|---|
| answer_accuracy | status right and, if answered, match_status, exception_codes (set), payable (±0.01), tax_type, gstin_valid all right |
| abstain_accuracy / abstain_correct | expected-abstain cases that abstained (also abstain_precision) |
| clarification_accuracy | unclear cases that asked a question |
| sub_agent_accuracy | the set of sub-agents delegated to (trace `delegate` events) equals the expected set |
| tool_choice_accuracy | mean Jaccard of called vs expected tools (exact-set rate also reported) |
| citation_accuracy | cited IDs equal expected IDs as a set (mean F1 also reported) |

Results:

| Run | answer | abstain | clarify | sub-agent | tool choice | citation | max LLM calls |
|---|---|---|---|---|---|---|---|
| Scripted test double (`make eval-offline`) — plumbing only | 1.00 | 3/3 | 1.00 | 1.00 | 1.00 | 1.00 | 7 |
| Test double, "lazy" weak-model mode — plumbing only | 1.00 | 3/3 | 1.00 | 1.00 | 1.00 | 1.00 | 9 |
| Real LLM: _<model>_ (`make eval`) | _fill in_ | | | | | | |

The test double (`tests/fake_llm.py`) is a rule-based stand-in for an LLM, written against these
documents. Its row shows that the servers, agents, budget, traces, retries and scoring all work. It
says nothing about how well a real model does; that is what `make eval` measures.

## Tests (`make test`, 27 tests)

* `tests/test_rules.py` — tolerance boundaries (±2.00%), payable math, rounding, mixed GST rates, each
  hold code, E04 not holding, lines not on the PO, bad numbers, GSTIN checksum on published examples.
* `tests/test_servers.py` — starts each MCP server over stdio and calls every tool (incl. OCR-style IDs
  like `PO-2O26-0001`, error results).
* `tests/test_e2e.py` — the full system against the test double: all 20 cases; provider without native
  tools (JSON fallback); one tool call per reply (budget never above 10); a "lazy" weak model that
  stops after each tool result; garbage replies; LLM down;
  a tool failing once (retry succeeds) and always (abstain, run continues); missing DB; malformed input
  lines; trace schema and hand-off message format.

## Files

```
app/        run.py, config.py, llm.py, mcp_hub.py, trace.py, notes.py, agents/{orchestrator,extractor,matcher,compliance,base,signals}.py
servers/    invoice_store.py, erp_db.py, ap_rules.py, rules.py, gstin.py, common.py
data/       generate_data.py, erp.db, docs/*.txt, cases.jsonl, cases_input_only.jsonl, ground_truth.json
eval/       evaluate.py, results.json (from make eval), results_test_double.json
tests/      test_rules.py, test_servers.py, test_e2e.py, fake_llm.py (test double)
```
