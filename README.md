# MOEX IIS

Интеллектуальная информационная система для поддержки инвестиционных решений по данным Московской биржи.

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

```powershell
docker compose up --build
```

API check:

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/status
curl.exe http://localhost:8000/predict/SBER
```

## CLI examples

```powershell
python -m app.cli ingest --ticker SBER --start 2024-01-01 --end 2024-12-31
python -m app.cli train --ticker SBER --start 2020-01-01 --end 2025-12-31
python -m app.cli backtest --ticker SBER
python -m app.cli predict --ticker SBER
```

## Notes

- Реальный `.env` файл с секретами не должен попадать в GitHub.
- Для публикации репозитория достаточно кода и шаблонов `.env.example`.
