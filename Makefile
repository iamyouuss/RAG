install:
	uv lock
	uv sync

run:
	clear
	uv run python -m src run_full_pipeline
debug:
	uv run python3 -m pdb main.py

lint:
	flake8 . /src
	mypy .  /src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 src/ main.py
	uv run mypy --strict src/ main.py

clean:
	rm -rf .mypy_cache
	rm -rf `find . -type d -name "__pycache__"`

fclean: clean
	rm -rf data/processed
	rm -rf data/output
	
	rm -rf uv.lock