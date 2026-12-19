PY      ?= .venv/bin/python
API     ?= http://localhost:8000
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: setup data bootstrap stack api worker mlflow ui build-ui test lint simulate simulate-drift up down logs clean du

setup:            ## create .venv with training + dev deps, install UI deps
	python3.11 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements/dev.txt
	cd frontend && npm ci

data:             ## download + build the public catalog (~270 MB download, cached)
	$(PY) -m scripts.prepare_data

bootstrap:        ## register the ImageNet baseline and train the first model, then exit
	$(PY) -m wearabout.worker --once

stack: build-ui   ## everything, no Docker: API + UI on :8000, worker, MLflow UI on :5001 (Ctrl-C stops all)
	$(MAKE) -j3 api worker mlflow

build-ui:
	cd frontend && npm run build

mlflow:           ## MLflow UI over the local registry
	$(PY) -m mlflow ui --backend-store-uri sqlite:///data/mlops/mlflow.db --port 5001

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

up:               ## optional: same stack in Docker (+ Prometheus); builds ~2.6 GB of images
	docker compose up --build -d

down:             ## stop Docker and delete its images + volume
	docker compose down -v --rmi local

logs:
	docker compose logs -f api worker

clean:            ## wipe local MLOps state (models, jobs, feedback); keeps the catalog
	rm -rf data/mlops

du:               ## what the project keeps on disk
	@du -sh data/catalog data/mlops .venv frontend/node_modules 2>/dev/null || true
