.PHONY: test ocr stats clean

test:
	python3 -m unittest discover -s tests -v

ocr:
	zsh ocr/build_ocr.sh

stats:
	python3 -m screenmind stats

clean:
	rm -rf __pycache__ screenmind/__pycache__ tests/__pycache__ ocr/vision-ocr dist build *.egg-info
