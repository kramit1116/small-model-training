.PHONY: install lint type test test-all check
install:
	pip install -e '.[dev,data]'
lint:
	ruff check src tests scripts
type:
	mypy
test:
	pytest -q -m 'not slow'
test-all:
	pytest -q
check: lint type test
