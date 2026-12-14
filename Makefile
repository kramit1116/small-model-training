.PHONY: install lint type test check
install:
	pip install -e '.[dev,data]'
lint:
	ruff check src tests scripts
type:
	mypy
test:
	pytest -q
check: lint type test
