PY      ?= .venv/bin/python
API     ?= http://localhost:8000
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: setup data bootstrap api worker ui dev test lint simulate simulate-drift up down logs clean

setup:            ## create .venv with training + dev deps, install UI deps
	python3.11 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements/dev.txt
	cd frontend && npm ci

data:             ## download + build the public catalog (~270 MB download, cached)
	$(PY) -m scripts.prepare_data

bootstrap:        ## register the ImageNet baseline and train the first model, then exit
	$(PY) -m wearabout.worker --once

api:              ## serve the API (+ built UI if frontend/dist exists) on :8000
	$(PY) -m uvicorn --factory wearabout.api.app:create_app --port 8000 --reload --reload-dir wearabout

worker:           ## run the training worker (watches triggers, runs jobs)
	$(PY) -m wearabout.worker

ui:               ## Vite dev server on :5173 (proxies /api to :8000)
	cd frontend && npm run dev

test:             ## Python tests (tiny synthetic catalog, CPU, ~10 s)
	$(PY) -m pytest

lint:
	cd frontend && npx eslint src

simulate:         ## 200 user-like requests with simulated thumbs up/down
	$(PY) -m scripts.simulate_traffic --api $(API) --n 200

simulate-drift:   ## dim, desaturated photos to trip the drift trigger
	$(PY) -m scripts.simulate_traffic --api $(API) --n 120 --rate 0 --drift

up:               ## full stack in Docker: api, worker, mlflow, prometheus
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api worker

clean:            ## wipe local MLOps state (models, jobs, feedback); keeps the catalog
	rm -rf data/mlops
