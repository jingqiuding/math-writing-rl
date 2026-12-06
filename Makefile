PYTHON ?= python3
MODEL_CONFIG ?= configs/models/qwen2.5-7b-instruct.json
TRAIN_CONFIG ?= configs/train/sft-qlora.json

.PHONY: help install-core install-dev install-train-deps doctor compile test \
	validate-config validate-configs ci

help:
	@echo "Offline targets:"
	@echo "  make test              Run the standard-library unit tests"
	@echo "  make compile           Byte-compile source and tests"
	@echo "  make validate-configs  Validate supported pairs and expected restrictions"
	@echo "  make ci                Run all offline CI checks"
	@echo ""
	@echo "Local environment targets (may access package indexes):"
	@echo "  make install-core"
	@echo "  make install-dev"
	@echo "  make install-train-deps  Install pinned training packages; install Torch separately"
	@echo "  make doctor"

install-core:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e '.[dev]'

install-train-deps:
	$(PYTHON) -m pip install -e '.[train,dev]'

doctor:
	PYTHONPATH=src $(PYTHON) -m mathwriting_rl doctor

compile:
	$(PYTHON) -m compileall -q src tests

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

validate-config:
	PYTHONPATH=src $(PYTHON) -m mathwriting_rl validate-config \
		--model-config $(MODEL_CONFIG) \
		--train-config $(TRAIN_CONFIG)

validate-configs:
	@set -eu; \
	for model in configs/models/*.json; do \
		for training in configs/train/*.json; do \
			case "$$model:$$training" in \
				*deepseek-r1-distill-qwen-7b.json:*grpo*.json) \
					if output=$$(PYTHONPATH=src $(PYTHON) -m mathwriting_rl validate-config \
						--model-config "$$model" --train-config "$$training" 2>&1); then \
						echo "Expected DeepSeek direct-generation restriction"; exit 1; \
					fi; \
					case "$$output" in *"does not support direct grpo generation"*) ;; \
						*) echo "$$output"; exit 1 ;; esac ;; \
				*) PYTHONPATH=src $(PYTHON) -m mathwriting_rl validate-config \
					--model-config "$$model" --train-config "$$training" >/dev/null ;; \
			esac; \
		done; \
	done
	@PYTHONPATH=src $(PYTHON) -m mathwriting_rl validate-config \
		--model-config configs/experiments/qwen36-tcs/model.json \
		--train-config configs/experiments/qwen36-tcs/sft.json >/dev/null
	@echo "All supported pairs validate; restricted DeepSeek generation pairs fail closed."

ci: compile validate-configs test
