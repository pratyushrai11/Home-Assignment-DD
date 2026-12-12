PY ?= python
CASES ?= data/cases.jsonl
OUT ?= out

.PHONY: install data test run eval eval-offline clean

install:            ## install exact package versions (Python 3.11)
	$(PY) -m pip install -r requirements.txt

data:               ## regenerate the synthetic DB, documents and test cases (deterministic)
	$(PY) data/generate_data.py

test:               ## unit + MCP server + end-to-end tests (uses the scripted test-double LLM)
	$(PY) -m pytest -q

run:                ## run the system on the 20 cases -> out/results.jsonl, out/traces/
	$(PY) -m app.run --input $(CASES) --output $(OUT)

eval:               ## run the 20 cases with the configured LLM and score them -> eval/results.json
	$(PY) -m eval.evaluate --cases $(CASES) --out $(OUT)/eval_run --results eval/results.json

eval-offline:       ## same pipeline with the scripted test-double LLM (plumbing check, NOT model quality)
	$(PY) -m tests.fake_llm --port 8799 & echo $$! > .fake_llm.pid; sleep 1; \
	LLM_BASE_URL=http://127.0.0.1:8799/v1 LLM_API_KEY=test LLM_MODEL=fake-scripted EVAL_LLM_NOTE="scripted test double, not a real model" \
	$(PY) -m eval.evaluate --cases $(CASES) --out $(OUT)/eval_offline --results eval/results_test_double.json; \
	status=$$?; kill `cat .fake_llm.pid`; rm -f .fake_llm.pid; exit $$status

clean:
	rm -rf $(OUT) .pytest_cache
