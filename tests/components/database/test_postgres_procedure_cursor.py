"""Controlled PostgreSQL stored-procedure cursor reading.

A procedure that returns a refcursor only hands the model a FETCH instruction
unless the tool executes the CALL and the FETCH inside one transaction. These
tests run real procedures on a local (embedded) PostgreSQL server and verify
both the rows that come back and that no cursor, transaction, or connection
state leaks into the next call. The tool-level test drives the built
``database_query`` tool with a mocked SQL-generation step.
"""

from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from private_gpt.components.tabular.database_query_generator import (
    DatabaseQueryGenerator,
    ErrorType,
    QueryResult,
)

pgserver = pytest.importorskip("pgserver", reason="pgserver is not installed")
psycopg2 = pytest.importorskip("psycopg2", reason="psycopg2 is not installed")

SCHEMA_DDL = """
CREATE SCHEMA app;

CREATE TABLE app.employees(id int, name text, dept text);
INSERT INTO app.employees
SELECT i, 'emp_' || i, 'dept_' || (i % 3) FROM generate_series(1, 60) AS i;

CREATE PROCEDURE app.get_employees(p_dept text, INOUT cur refcursor)
LANGUAGE plpgsql AS $$
BEGIN
  OPEN cur FOR SELECT id, name, dept FROM app.employees WHERE dept = p_dept ORDER BY id;
END;
$$;

CREATE PROCEDURE app.get_employees_named(p_dept text, INOUT cur refcursor)
LANGUAGE plpgsql AS $$
BEGIN
  OPEN cur FOR SELECT id, name FROM app.employees WHERE dept = p_dept ORDER BY id;
END;
$$;

CREATE PROCEDURE app.get_two_same_sets(INOUT cur1 refcursor, INOUT cur2 refcursor)
LANGUAGE plpgsql AS $$
BEGIN
  OPEN cur1 FOR SELECT id, name, dept FROM app.employees WHERE id <= 10 ORDER BY id;
  OPEN cur2 FOR SELECT id, name, dept FROM app.employees WHERE id > 10 AND id <= 20 ORDER BY id;
END;
$$;

CREATE PROCEDURE app.get_two_different_sets(INOUT cur1 refcursor, INOUT cur2 refcursor)
LANGUAGE plpgsql AS $$
BEGIN
  OPEN cur1 FOR SELECT id, name, dept FROM app.employees WHERE id <= 5 ORDER BY id;
  OPEN cur2 FOR SELECT dept, count(*) AS total FROM app.employees GROUP BY dept ORDER BY dept;
END;
$$;

CREATE PROCEDURE app.get_empty(INOUT cur refcursor)
LANGUAGE plpgsql AS $$
BEGIN
  OPEN cur FOR SELECT id, name, dept FROM app.employees WHERE false;
END;
$$;

CREATE PROCEDURE app.boom(INOUT cur refcursor)
LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION 'procedure exploded';
END;
$$;

CREATE PROCEDURE app.slow(INOUT cur refcursor)
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_sleep(5);
  OPEN cur FOR SELECT 1 AS id;
END;
$$;

CREATE PROCEDURE app.count_employees(OUT total int)
LANGUAGE plpgsql AS $$
BEGIN
  SELECT count(*) INTO total FROM app.employees;
END;
$$;

CREATE PROCEDURE app.delete_all()
LANGUAGE plpgsql AS $$
BEGIN
  DELETE FROM app.employees;
END;
$$;
"""


@pytest.fixture(scope="module")
def postgres_uri(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    server = pgserver.get_server(tmp_path_factory.mktemp("pg_procedure_cursor"))
    uri = server.get_uri()
    conn = psycopg2.connect(uri)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(SCHEMA_DDL)
    conn.close()
    try:
        yield uri
    finally:
        server.cleanup()


def _generator(uri: str, **overrides: object) -> DatabaseQueryGenerator:
    kwargs: dict[str, object] = {
        "batch_size": 7,
        "timeout_seconds": 30,
        "max_mb_result": 10,
        "max_procedure_rows": 1000,
    }
    kwargs.update(overrides)
    gen = DatabaseQueryGenerator(connection_string=uri, **kwargs)  # type: ignore[arg-type]
    return gen


def _run(gen: DatabaseQueryGenerator, sql: str) -> QueryResult:
    try:
        return gen._query(sql)
    finally:
        pass


def _assert_clean_state(gen: DatabaseQueryGenerator, *, strict: bool = True) -> None:
    """No cursor (and, for the procedure path, no transaction) may survive."""
    conn = gen._connection
    assert conn is not None
    assert not conn.closed
    if strict:
        assert not conn.in_transaction()
    open_cursors = conn.exec_driver_sql("SELECT count(*) FROM pg_cursors").scalar()
    assert open_cursors == 0


# ---------------------------------------------------------------------------
# Statement splitting / validation (no database needed)
# ---------------------------------------------------------------------------


def test_split_statements_ignores_semicolons_in_literals() -> None:
    gen = _generator("postgresql://u:p@localhost:5432/db")
    sql = "CALL app.p('a;b', $$c;d$$); FETCH ALL FROM \"cur;1\"; -- tail;\nFETCH NEXT FROM cur2"
    assert gen._split_sql_statements(sql) == [
        "CALL app.p('a;b', $$c;d$$)",
        'FETCH ALL FROM "cur;1"',
        "FETCH NEXT FROM cur2",
    ]


def test_procedure_call_detection() -> None:
    gen = _generator("postgresql://u:p@localhost:5432/db")
    assert gen._is_postgres_procedure_call("CALL app.p(1)")
    assert gen._is_postgres_procedure_call("CALL app.p(1, 'c'); FETCH ALL FROM \"c\"")
    assert not gen._is_postgres_procedure_call("SELECT * FROM app.employees")
    assert not gen._is_postgres_procedure_call("SELECT 'CALL not_a_call()'")


def test_procedure_call_detection_is_postgres_only() -> None:
    gen = _generator("mysql+pymysql://u:p@localhost:3306/db")
    assert not gen._is_postgres_procedure_call("CALL app.p(1)")


def test_append_cursor_parameters_positional_and_named() -> None:
    gen = _generator("postgresql://u:p@localhost:5432/db")
    assert (
        gen._append_cursor_parameters("CALL app.p('x', 3)", ["c1"])
        == "CALL app.p('x', 3, 'c1')"
    )
    assert (
        gen._append_cursor_parameters("CALL app.p(p_dept := 'x')", ["c1", "c2"])
        == "CALL app.p('x', 'c1', 'c2')"
    )


def test_disallowed_statements_return_explainable_error(
    postgres_uri: str,
) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.get_empty('c'); DROP TABLE app.employees")
        assert result.error is not None
        assert result.error.type == ErrorType.RETURNED_SQL_CURSOR
        assert "DROP TABLE app.employees" in result.error.description
        assert result.row_count == -1
        # The table must still be there: nothing executed.
        check = _run(gen, "SELECT count(*) AS n FROM app.employees")
        assert check.rows[0][0] == 60
    finally:
        gen.close()


# ---------------------------------------------------------------------------
# Controlled cursor reading against the local PostgreSQL server
# ---------------------------------------------------------------------------


def test_call_with_model_supplied_cursor_and_fetch(postgres_uri: str) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(
            gen, "CALL app.get_employees('dept_1', 'my_cur'); FETCH ALL FROM \"my_cur\""
        )
        assert result.error is None
        assert result.columns == ["id", "name", "dept"]
        assert result.row_count == 20
        assert result.rows[0][1] == "emp_1"
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_call_without_cursor_parameter_is_retried(postgres_uri: str) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.get_employees('dept_2')")
        assert result.error is None
        assert result.row_count == 20
        assert result.rows[0][1] == "emp_2"
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_call_with_named_notation_is_retried(postgres_uri: str) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.get_employees_named(p_dept := 'dept_0')")
        assert result.error is None
        assert result.row_count == 20
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_row_limit_truncates_with_warning(postgres_uri: str) -> None:
    gen = _generator(postgres_uri, max_procedure_rows=5)
    try:
        result = _run(gen, "CALL app.get_employees('dept_1')")
        assert result.error is None
        assert result.row_count == 5
        assert result.warning is not None
        assert "row limit" in result.warning.lower()
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_empty_cursor_is_explainable(postgres_uri: str) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.get_empty('c')")
        assert result.error is None
        assert result.row_count == 0
        assert result.rows == []
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_multiple_result_sets_with_same_columns_are_merged(
    postgres_uri: str,
) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.get_two_same_sets()")
        assert result.error is None
        assert result.columns == ["id", "name", "dept"]
        assert result.row_count == 20
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_multiple_result_sets_with_different_columns_are_explained(
    postgres_uri: str,
) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.get_two_different_sets()")
        assert result.error is None
        assert result.columns == ["id", "name", "dept"]
        assert result.row_count == 5
        assert result.warning is not None
        assert "2 result sets" in result.warning
        assert "Omitted result sets" in result.warning
        assert "dept, total" in result.warning
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_failing_procedure_returns_error_and_cleans_up(postgres_uri: str) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.boom('c')")
        assert result.error is not None
        assert "procedure exploded" in result.error.description
        assert result.row_count == -1
        _assert_clean_state(gen)

        # The next call on the same connection must not inherit any state.
        followup = _run(gen, "SELECT count(*) AS n FROM app.employees")
        assert followup.error is None
        assert followup.rows[0][0] == 60
    finally:
        gen.close()


def test_slow_procedure_hits_time_limit(postgres_uri: str) -> None:
    gen = _generator(postgres_uri, timeout_seconds=1)
    try:
        result = _run(gen, "CALL app.slow('c')")
        assert result.error is not None
        assert "timeout" in result.error.description.lower()
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_procedure_without_cursor_returns_out_params(postgres_uri: str) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "CALL app.count_employees()")
        assert result.error is None
        assert result.row_count == 1
        assert result.rows[0][0] == 60
        _assert_clean_state(gen)
    finally:
        gen.close()


def test_normal_select_behavior_is_unchanged(postgres_uri: str) -> None:
    gen = _generator(postgres_uri)
    try:
        result = _run(gen, "SELECT name, dept FROM app.employees WHERE id = 7")
        assert result.error is None
        assert result.row_count == 1
        assert result.rows[0][0] == "emp_7"
        # The plain SELECT path keeps its pre-existing behavior (an implicit
        # transaction may stay open); only cursors must never leak.
        _assert_clean_state(gen, strict=False)
    finally:
        gen.close()


def test_readonly_procedure_cannot_write(postgres_uri: str) -> None:
    gen = _generator(postgres_uri, is_readonly=True)
    try:
        result = _run(gen, "CALL app.delete_all()")
        assert result.error is not None
        assert "read-only" in result.error.description.lower()
        _assert_clean_state(gen)

        # Nothing was deleted, and the connection still works.
        followup = _run(gen, "SELECT count(*) AS n FROM app.employees")
        assert followup.rows[0][0] == 60
    finally:
        gen.close()


# ---------------------------------------------------------------------------
# Tool-level: the built database_query tool with a mocked SQL generation step
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_database_query_tool_returns_procedure_rows(
    postgres_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from private_gpt.chat.input_models import BlobVisibilityMode
    from private_gpt.components.cache import MemoryCache
    from private_gpt.components.tools.builders.database_query_builder import (
        DatabaseQueryToolBuilder,
    )
    from private_gpt.events.models import BinaryBlock, TextBlock
    from private_gpt.server.utils.artifact_input import SqlDatabaseArtifact

    generated_sql = "CALL app.get_employees('dept_1')"
    monkeypatch.setattr(
        DatabaseQueryGenerator,
        "generate_sql_query",
        AsyncMock(return_value=generated_sql),
    )

    settings = MagicMock()
    settings.code_execution.provider = None
    settings.database_query.batch_size = 100
    settings.database_query.timeout_seconds = 30
    settings.database_query.max_mb_result = 10
    settings.database_query.max_procedure_rows = 1000

    builder = DatabaseQueryToolBuilder(
        settings=settings,
        llm_component=MagicMock(),
        cache=MemoryCache(max_entries=100),
        file_service=MagicMock(),
    )
    tool = await builder.build_tool(
        sql_artifacts=[SqlDatabaseArtifact(connection_string=postgres_uri)],
        blob_visibility=BlobVisibilityMode.BINARY,
    )

    blocks = await tool.async_fn(query="list employees of dept_1")

    text_blocks = [b for b in blocks if isinstance(b, TextBlock)]
    csv_blocks = [b for b in blocks if isinstance(b, BinaryBlock)]
    assert any("Row Count: 20" in b.text for b in text_blocks)
    assert csv_blocks, "expected the procedure result as a CSV block"
    import base64

    csv_text = base64.b64decode(csv_blocks[0].source.data).decode()
    assert "emp_1" in csv_text
