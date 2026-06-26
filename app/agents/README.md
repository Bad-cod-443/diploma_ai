# Исправленный Claude-пайплайн

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Скопируйте `.env.example` в `.env` и вставьте API-ключ.

## Запуск

```bash
python agents_pipeline.py
```

## Тесты без реальных API-запросов

```bash
pytest -q
```

`SearcherAgent` намеренно отказывается работать без `SourceChunk`.
В production список источников должен приходить из RAG, PDF-парсера
или поискового сервиса.
