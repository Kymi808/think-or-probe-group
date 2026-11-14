Think-or-Probe report

Open Think-or-Probe-Report.pdf. Edit main.tex and sections/*.tex.
The author is intentionally listed as Think-or-Probe Project Team.

Build the PDF with an existing TeX Live/MiKTeX installation:
  make
or:
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The supplied figures and tables are ready to compile. Regenerating tables and
checking evidence uses Python's standard library only:
  python3 scripts/export_evidence.py
  python3 scripts/validate.py

To regenerate the seven vector PDF figures in an isolated environment:
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements-report.txt
  .venv/bin/python scripts/figures.py

Pinned figure dependencies record the generation environment. A compatible
Matplotlib/NumPy installation can also rebuild the plots; font metrics may vary.
Neither the document build nor these scripts trains models or reads responses.

evidence/summary.json.gz contains aggregate development statistics, not raw
data or user records. The CSV files expose every policy result and paired
comparison. source-manifest.json binds the projection to the original saved
metric and audit files. report-checks.json records numerical/privacy checks.
Existing saved intervals and support flags are preserved; no new bootstrap
or outcome-dependent model selection is performed.

Optional re-export for maintainers with the original completed campaign:
  python3 scripts/export_evidence.py --campaign /path/to/campaign-directory
Do not point this command at raw data. It reads named aggregate report/audit
files and their bound final closeout test receipts, not model weights or responses.

This is a single-column development research report, not independent final-test
confirmation. The source retains negative results, historical gate decisions,
timing qualifications, and unresolved backend/forward limitations. The report
package does not include private paths, hardware identifiers/specifications,
internal prompts, raw datasets, model weights, or the original repository history.
Scientific method and third-party bibliographic attribution remain included.

The separate runnable project demo and its checkpoint/data bundle have a narrower
scope than full campaign reproduction. This report does not change that scope.
