.PHONY: install lint format typecheck test up-local down smoke

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy shared
	uv run mypy services/voice-gateway/app
	uv run mypy services/rag-indexer/app

test:
	uv run pytest tests/unit

up-local:
	@if [ -f docker-compose.yml ]; then \
		docker compose up -d --build; \
	else \
		echo "docker-compose.yml not found yet; local Compose stack arrives in a later ticket."; \
	fi

down:
	@if [ -f docker-compose.yml ]; then \
		docker compose down; \
	else \
		echo "docker-compose.yml not found yet; nothing to stop."; \
	fi

smoke:
	@if [ -f scripts/smoke_test_local.py ]; then \
		uv run python scripts/smoke_test_local.py; \
	else \
		echo "scripts/smoke_test_local.py not found yet; smoke tests arrive in a later ticket."; \
	fi
