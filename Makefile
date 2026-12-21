.PHONY: reproduce figures tables verify clean-outputs

PY = python -m

# Everything in the paper, from frozen artefacts, in dependency order.
reproduce: tables figures
	@echo ""
	@echo "reproduce: complete"

# p7_accuracy_lm must precede tab02 - it derives the language-model
# classification AUROC that tab02 reads.
tables:
	$(PY) src.viz.p7_accuracy_lm
	$(PY) src.viz.tab01_datasets
	$(PY) src.viz.tab02_accuracy
	$(PY) src.viz.tab03_conformal

figures:
	$(PY) src.viz.fig01_protocol_schematic
	$(PY) src.viz.fig02_leakage_audit
	$(PY) src.viz.fig03_accuracy_by_split
	$(PY) src.viz.fig04_coverage_vs_shift
	$(PY) src.viz.fig05_repair
	$(PY) src.viz.fig06_scale_calibration

# Lock condition 2: byte-identical tables, visually identical figures.
# Hashes every table before and after a full regeneration and reports any
# that changed. Figures are not byte-compared: matplotlib embeds a creation
# timestamp in both PDF and PNG metadata.
verify:
	$(PY) src.viz.verify_reproduce

clean-outputs:
	rm -f results/tables/table*.csv results/tables/table*.tex
	rm -f results/figures/fig0*__*.pdf results/figures/fig0*__*.png
