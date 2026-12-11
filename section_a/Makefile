.PHONY: test eval data

PYTHON ?= python

data:
	$(PYTHON) data/generate_data.py
	$(PYTHON) data/build_eval_cases.py

test:
	$(PYTHON) -m pytest tests/ -v

eval:
	$(PYTHON) eval/run_eval.py
