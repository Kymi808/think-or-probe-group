PYTHON ?= python3

.PHONY: all evidence figures check clean
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cp main.pdf Think-or-Probe-Report.pdf

evidence:
	$(PYTHON) scripts/export_evidence.py

figures:
	$(PYTHON) scripts/figures.py

check:
	$(PYTHON) scripts/validate.py

clean:
	latexmk -c main.tex
