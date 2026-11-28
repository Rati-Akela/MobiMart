.PHONY: install run test lint pipeline
install:
	pip install -r requirements-dev.txt
run:
	streamlit run app.py
test:
	pytest
lint:
	ruff check . && ruff format --check .
pipeline:
	python -m mobimart.pipeline
