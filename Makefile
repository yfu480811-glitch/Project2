.PHONY: install lint test run-cli run-api

install:
	pip install -r requirements.txt

lint:
	ruff check .
	black --check .
	mypy src

test:
	pytest -q

run-cli:
	PYTHONPATH=src python -m agent_nlu.demo_cli

run-api:
	PYTHONPATH=src uvicorn agent_nlu.service:app --host 0.0.0.0 --port 8000 --reload
