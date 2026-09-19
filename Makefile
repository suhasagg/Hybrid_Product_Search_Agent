install:
	pip install -r requirements.txt
run:
	uvicorn app.main:app --reload
qdrant:
	docker compose up qdrant -d
test:
	pytest -q
