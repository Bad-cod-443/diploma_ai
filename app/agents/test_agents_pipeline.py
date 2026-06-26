from unittest.mock import Mock

import pytest

from agents_pipeline import (
    AgentInputError,
    AppConfig,
    ChapterResult,
    ChapterValidationError,
    Evidence,
    Fact,
    FactExtractionResult,
    SearcherAgent,
    SourceChunk,
    WriterAgent,
)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(api_key="test-key")


@pytest.fixture
def source() -> SourceChunk:
    return SourceChunk(
        source_id="SRC-001",
        title="Test source",
        text="Подтверждённый тестовый фрагмент.",
        page=1,
    )


@pytest.fixture
def facts() -> FactExtractionResult:
    return FactExtractionResult(
        topic="Тестовая тема",
        facts=[
            Fact(
                fact_id="FACT-001",
                statement="Подтверждённый факт.",
                evidence=[
                    Evidence(
                        source_id="SRC-001",
                        page=1,
                        fragment="Подтверждённый тестовый фрагмент.",
                    )
                ],
            )
        ],
    )


def test_searcher_rejects_empty_sources(config: AppConfig) -> None:
    searcher = SearcherAgent(gateway=Mock(), config=config)

    with pytest.raises(AgentInputError):
        searcher.extract_facts("Тема", [])


def test_searcher_rejects_empty_topic(
    config: AppConfig,
    source: SourceChunk,
) -> None:
    searcher = SearcherAgent(gateway=Mock(), config=config)

    with pytest.raises(AgentInputError):
        searcher.extract_facts("", [source])


def test_writer_rejects_empty_facts(config: AppConfig) -> None:
    writer = WriterAgent(gateway=Mock(), config=config)
    empty = FactExtractionResult(topic="Тема", facts=[])

    with pytest.raises(AgentInputError):
        writer.generate_chapter("Глава", empty)


def test_writer_validation_accepts_known_fact(
    facts: FactExtractionResult,
) -> None:
    result = ChapterResult(
        chapter_title="Глава",
        text="Подтверждённое утверждение [FACT-001].",
        fact_ids_used=["FACT-001"],
        unsupported_claims=[],
    )

    WriterAgent._validate_result(result, facts)


def test_writer_validation_rejects_unknown_reference(
    facts: FactExtractionResult,
) -> None:
    result = ChapterResult(
        chapter_title="Глава",
        text="Неподтверждённое утверждение [FACT-999].",
        fact_ids_used=["FACT-999"],
        unsupported_claims=[],
    )

    with pytest.raises(ChapterValidationError):
        WriterAgent._validate_result(result, facts)


def test_writer_validation_rejects_unsupported_claims(
    facts: FactExtractionResult,
) -> None:
    result = ChapterResult(
        chapter_title="Глава",
        text="Подтверждённое утверждение [FACT-001].",
        fact_ids_used=["FACT-001"],
        unsupported_claims=["Новое утверждение без источника"],
    )

    with pytest.raises(ChapterValidationError):
        WriterAgent._validate_result(result, facts)


def test_searcher_validation_rejects_fake_evidence(
    source: SourceChunk,
) -> None:
    result = FactExtractionResult(
        topic="Тестовая тема",
        facts=[
            Fact(
                fact_id="FACT-001",
                statement="Факт",
                evidence=[
                    Evidence(
                        source_id="SRC-001",
                        page=1,
                        fragment="Текста, которого нет в источнике.",
                    )
                ],
            )
        ],
    )

    with pytest.raises(Exception):
        SearcherAgent._validate_result(
            result,
            expected_topic="Тестовая тема",
            sources={"SRC-001": source},
        )
