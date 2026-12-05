.PHONY: up down logs test train status

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	docker compose run --rm --no-deps -e DATA_MODE=offline api pytest -v

train:
	docker compose run --rm api python -m src.cli train --reason make_train

status:
	docker compose ps
