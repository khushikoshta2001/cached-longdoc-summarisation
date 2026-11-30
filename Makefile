PY ?= python

.PHONY: test gradcheck smoke memory full report clean
test:
	$(PY) -m pytest tests -q
gradcheck:
	$(PY) run.py --stage gradcheck
smoke:
	$(PY) run.py --stage all --smoke --n 4
memory:
	$(PY) run.py --stage memory
full:
	$(PY) run.py --stage all
report:
	$(PY) run.py --stage report
clean:
	rm -rf runs cache
