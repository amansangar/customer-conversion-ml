.PHONY: install test train-fast train-full predict package

install:
	python -m pip install -r requirements.txt

test:
	python -m pytest

train-fast:
	python -m src.main --mode fast

train-full:
	python -m src.main --mode full

predict:
	python -m src.predict --input data/prediction_template.csv --output outputs/template_predictions.csv

package:
	python scripts/make_submission_zip.py
