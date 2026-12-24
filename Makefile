RUN ?= uv run

SUBJECT ?= 1
EXP_RUN ?= 4

.PHONY: setup download train predict evaluate visualize visualize-filter benchmark clean fclean

setup:
	uv sync
	git config core.hooksPath .githooks

download:
	$(RUN) python -m tpv.download --subjects $(SUBJECT)

train:
	$(RUN) python mybci.py $(SUBJECT) $(EXP_RUN) train

predict:
	$(RUN) python mybci.py $(SUBJECT) $(EXP_RUN) predict

evaluate:
	$(RUN) python mybci.py

visualize:
	$(RUN) python -m tpv.visualize

visualize-filter:
	$(RUN) python -m tpv.visualize --verify-filter

benchmark:
	$(RUN) python scripts/benchmark.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf models/*.joblib plots/*.png

fclean: clean
	rm -rf .venv data/*
