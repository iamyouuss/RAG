install:
	uv lock
	uv sync

run:
	clear
	uv run python -m src index --max_chunk_size 2000
	@echo "-----------------------------------------------------------------------------------------------------------------------------------------"
	uv run python -m src search_dataset data/datasets/UnansweredQuestions/dataset_docs_public.json 10 data/output/search_results/UnansweredQuestions
	@echo "-----------------------------------------------------------------------------------------------------------------------------------------"
	uv run python -m src search_dataset data/datasets/UnansweredQuestions/dataset_code_public.json 10 data/output/search_results/UnansweredQuestions
	@echo "-----------------------------------------------------------------------------------------------------------------------------------------"
	uv run python -m src evaluate data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets/AnsweredQuestions/dataset_docs_public.json
	@echo "-----------------------------------------------------------------------------------------------------------------------------------------"
	uv run python -m src evaluate data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets/AnsweredQuestions/dataset_code_public.json
	@echo "-----------------------------------------------------------------------------------------------------------------------------------------"
	./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets/AnsweredQuestions/dataset_docs_public.json 10 2000
	@echo "-----------------------------------------------------------------------------------------------------------------------------------------"
	./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets/AnsweredQuestions/dataset_code_public.json 10 2000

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