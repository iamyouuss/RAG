BLUE   := \033[34m
GREEN  := \033[32m
YELLOW := \033[33m
RESET  := \033[0m

MAX_CHUNK  := 2000
K          := 10
UQST_DIR   := data/datasets/UnansweredQuestions
AQST_DIR   := data/datasets/AnsweredQuestions
SSR_DIR    := data/output/search_results/UnansweredQuestions
SSRA_DIR   := data/output/search_results_and_answer/UnansweredQuestions
DATASETS   := dataset_docs_public.json dataset_code_public.json
MOULINETTE ?= ./moulinette

install:
	uv lock
	uv sync

run:
	clear
	uv run python -m src run_full_pipeline
debug:
	uv run python3 -m pdb main.py

lint:
	uv run flake8 ./src
	uv run mypy ./src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 src/
	uv run mypy --strict src/

clean:
	rm -rf .mypy_cache
	rm -rf `find . -type d -name "__pycache__"`

fclean: clean
	rm -rf data/processed
	rm -rf data/output
	
	rm -rf uv.lock

full_pipeline:
	@printf "======================================================================\n"
	@printf "$(YELLOW)================ VLLM RAG PIPELINE - EVALUATION ======================$(RESET)\n"
	@printf "======================================================================\n\n"
	@printf "$(BLUE)[1/4] INDEXING RAW DATA$(RESET)\n"
	uv run python -m src index --max_chunk_size $(MAX_CHUNK)
	@printf "\n$(BLUE)[2/4] RETRIEVING SOURCES$(RESET)\n"
	@set -e; for ds in $(DATASETS); do \
		printf "> Processing %s...\n" "$$ds"; \
		uv run python -m src search_dataset \
			--dataset_path $(UQST_DIR)/$$ds \
			--k $(K) \
			--save_directory $(SSR_DIR); \
	done
	@printf "$(BLUE)[3/4] OFFICIAL MOULINETTE EVALUATION$(RESET)\n"
	@if [ -x "$(MOULINETTE)" ]; then \
		set -e; for ds in $(DATASETS); do \
			printf "[%s]\n" "$$ds"; \
			$(MOULINETTE) evaluate_student_search_results \
				$(SSR_DIR)/$$ds \
				$(AQST_DIR)/$$ds \
				--k $(K) \
				--max_context_length $(MAX_CHUNK); \
			printf "\n"; \
		done; \
	else \
		printf "$(YELLOW)Moulinette not found at '%s' (skipped).$(RESET)\n" "$(MOULINETTE)"; \
	fi
	@printf "$(BLUE)[4/4][GENERATION] ANSWERING DATASETS$(RESET)\n"
	@set -e; for ds in $(DATASETS); do \
		printf "> Generating answers for %s...\n" "$$ds"; \
		uv run python -m src answer_dataset \
			--student_search_results_path $(SSR_DIR)/$$ds \
			--save_directory $(SSRA_DIR); \
	done
	@printf "======================================================================\n"
	@printf "$(GREEN)======================= PIPELINE COMPLETED ===========================$(RESET)\n"
	@printf "======================================================================\n"
	
	
.PHONY: install run debug lint lint-strict clean fclean run_pipeline