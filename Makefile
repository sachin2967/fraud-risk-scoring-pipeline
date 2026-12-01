.PHONY: train train-v2 api dashboard test lint docker

PYTHON ?= python
TRIALS ?= 40

train:
	$(PYTHON) scripts/evaluate_openml_benchmark.py

# Tuned, calibrated, explainable challenger + registry + promotion gate.
train-v2:
	$(PYTHON) scripts/train_v2.py --trials $(TRIALS) --promote

api:
	$(PYTHON) -m uvicorn api.app:app --host 127.0.0.1 --port 8000

dashboard:
	$(PYTHON) -m streamlit run streamlit_app/app.py

lint:
	$(PYTHON) -m ruff check .

test: lint
	$(PYTHON) -m pytest -q

docker:
	docker compose up --build
