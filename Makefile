RUN ?= uv run
SUBJECT ?= 4
EXP_RUN ?= 14

.PHONY: setup train predict evaluate visualize benchmark clean fclean

setup:
	uv sync

train:
	$(RUN) python mybci.py $(SUBJECT) $(EXP_RUN) train

predict:
	$(RUN) python mybci.py $(SUBJECT) $(EXP_RUN) predict

evaluate:
	$(RUN) python mybci.py

visualize:
	$(RUN) python visualize.py --subject $(SUBJECT) --run $(EXP_RUN)

benchmark:
	$(RUN) python scripts/benchmark.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf models/*.joblib plots/*.png

fclean: clean
	rm -rf .venv data/*
