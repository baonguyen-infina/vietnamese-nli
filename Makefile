.PHONY: install test test-network lint pack
install:
	uv venv --python 3.12 && uv pip install -e ".[dev,tracking,modal]"
test:
	.venv/bin/pytest -q
test-network:
	.venv/bin/pytest -q -m network
lint:
	.venv/bin/ruff check src tests deploy
pack:
	.venv/bin/vnli pack
