# MOEX IIS

Интеллектуальная информационная система для поддержки инвестиционных решений по данным Московской биржи.

Telegram-бот пользовательского интерфейса: `@mnogodengifarmbot`.

## Structure

- `app/` — основной код приложения
- `tests/` — тесты
- `.env.example` — шаблон переменных окружения для Docker
- `.env.local.example` — шаблон переменных окружения для локального запуска
- `.env.pycharm.example` — шаблон переменных окружения для PyCharm

## Main services

- FastAPI API: `app/api/main.py`
- Telegram bot: `app/bot_service.py`
- Prefect flows: `app/flows.py`
- CLI: `app/cli.py`
- ML pipeline: `app/ml/`
- Storage adapters: `app/storage/`

## Run with Docker

Create `.env` from the template and fill in local credentials:

```powershell
Copy-Item .env.example .env
```

Required values include PostgreSQL and MinIO credentials. To run the Telegram bot, also set `TELEGRAM_BOT_TOKEN` in `.env`.

Run infrastructure and API:

```powershell
docker compose up --build -d
```

Run optional Telegram bot and Prefect services:

```powershell
docker compose --profile bot --profile flows up --build -d
```

API check:

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/status
curl.exe http://localhost:8000/predict/SBER
```

Prefect UI is available at `http://localhost:4200`, MinIO Console at `http://localhost:9001`.

Manual flow runs:

```powershell
docker exec prefect-runner python -m app.flow_runner update
docker exec prefect-runner python -m app.flow_runner retrain
```

## CLI examples

```powershell
python -m app.cli ingest --ticker SBER --start 2024-01-01 --end 2024-12-31
python -m app.cli train --ticker SBER --start 2020-01-01 --end 2025-12-31
python -m app.cli backtest --ticker SBER
python -m app.cli predict --ticker SBER
```

