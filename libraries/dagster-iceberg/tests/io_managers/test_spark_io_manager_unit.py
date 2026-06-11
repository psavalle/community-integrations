"""Mocked unit tests for the Spark Iceberg IO manager.

Unlike ``test_spark_io_manager.py`` (which talks to a real Spark Connect cluster and
is skipped on CI), these tests mock the SparkSession/DataFrame so they run anywhere
pyspark is importable.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

pytest.importorskip("pyspark")

from dagster._core.storage.db_io_manager import TableSlice
from pyspark.errors import AnalysisException

from dagster_iceberg.io_manager.spark import (
    SparkIcebergDbClient,
    SparkIcebergTypeHandler,
)


def _chainable_writer() -> MagicMock:
    """A writer mock whose builder methods return the writer itself."""
    writer = MagicMock()
    writer.option.return_value = writer
    writer.options.return_value = writer
    writer.tableProperty.return_value = writer
    writer.partitionedBy.return_value = writer
    return writer


def _output_context(
    *,
    resource_config: dict | None = None,
    definition_metadata: dict | None = None,
    run_id: str = "run-123",
    partition_key: str | None = None,
) -> MagicMock:
    context = MagicMock()
    context.resource_config = resource_config
    context.definition_metadata = definition_metadata or {}
    context.run_id = run_id
    context.has_asset_partitions = partition_key is not None
    context.partition_key = partition_key
    return context


def _table_slice() -> TableSlice:
    return TableSlice(table="t", schema="db", partition_dimensions=[])


def _spark_field(name: str, type_str: str) -> MagicMock:
    field = MagicMock()
    field.name = name
    field.dataType.simpleString.return_value = type_str
    return field


def _connection(
    *, table_exists: bool, snapshots: list | None = None
) -> tuple[MagicMock, MagicMock, MagicMock]:
    connection = MagicMock()
    connection.catalog.tableExists.return_value = table_exists
    # Snapshots metadata query (used by _add_output_metadata).
    connection.sql.return_value.collect.return_value = snapshots or []
    writer = _chainable_writer()
    obj = MagicMock()
    obj.writeTo.return_value = writer
    obj.schema.fields = [_spark_field("a", "int"), _spark_field("b", "string")]
    return connection, obj, writer


# --- nested namespaces (req 1) -------------------------------------------------


def test_ensure_schema_exists_nested():
    connection = MagicMock()
    SparkIcebergDbClient.ensure_schema_exists(
        context=MagicMock(),
        table_slice=TableSlice(
            table="t", schema="top.nested.deep", database="cat", partition_dimensions=[]
        ),
        connection=connection,
    )
    issued = [call.args[0] for call in connection.sql.call_args_list]
    assert issued == [
        "CREATE SCHEMA IF NOT EXISTS cat.top",
        "CREATE SCHEMA IF NOT EXISTS cat.top.nested",
        "CREATE SCHEMA IF NOT EXISTS cat.top.nested.deep",
    ]


# --- dagster-managed properties (req 6) ----------------------------------------


def test_handle_output_sets_dagster_properties_on_create():
    connection, obj, writer = _connection(table_exists=False)
    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=_output_context(run_id="run-abc"),
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )
    # snapshot-property options carry the dagster-managed keys
    snapshot_opts = {
        call.args[0]: call.args[1] for call in writer.option.call_args_list
    }
    assert snapshot_opts["snapshot-property.dagster-run-id"] == "run-abc"
    assert snapshot_opts["snapshot-property.created-by"] == "dagster"
    # table properties mirrored on create
    table_props = {
        call.args[0]: call.args[1] for call in writer.tableProperty.call_args_list
    }
    assert table_props["dagster-run-id"] == "run-abc"
    writer.create.assert_called_once()


def test_handle_output_prefixes_dagster_properties():
    connection, obj, writer = _connection(table_exists=False)
    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=_output_context(
            resource_config={"property_name_prefix": "dagster/"}, run_id="run-xyz"
        ),
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )
    snapshot_opts = {
        call.args[0]: call.args[1] for call in writer.option.call_args_list
    }
    assert snapshot_opts["snapshot-property.dagster/dagster-run-id"] == "run-xyz"
    assert "snapshot-property.dagster-run-id" not in snapshot_opts


def test_handle_output_existing_table_overwrites_partitions():
    connection, obj, writer = _connection(table_exists=True)
    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=_output_context(),
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )
    writer.overwritePartitions.assert_called_once()
    writer.create.assert_not_called()
    # tableProperty is only valid on create, so it must not be used here.
    writer.tableProperty.assert_not_called()


# --- default_table_properties (req 7) ------------------------------------------


def test_handle_output_merges_default_table_properties_on_create():
    connection, obj, writer = _connection(table_exists=False)
    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=_output_context(
            resource_config={
                "default_table_properties": {"shared": "from_default", "d": "1"}
            },
            definition_metadata={
                "table_properties": {"shared": "from_metadata", "m": "2"}
            },
        ),
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )
    table_props = {
        call.args[0]: call.args[1] for call in writer.tableProperty.call_args_list
    }
    # metadata wins on conflicts; defaults fill in the rest
    assert table_props["shared"] == "from_metadata"
    assert table_props["d"] == "1"
    assert table_props["m"] == "2"


def test_handle_output_alters_user_properties_on_existing_table():
    connection, obj, _writer = _connection(table_exists=True)
    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=_output_context(
            resource_config={"default_table_properties": {"owner": "data-team"}},
        ),
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )
    alter_calls = [
        call.args[0]
        for call in connection.sql.call_args_list
        if call.args and "ALTER TABLE" in call.args[0]
    ]
    assert alter_calls == ["ALTER TABLE db.t SET TBLPROPERTIES ('owner' = 'data-team')"]


# --- create-race tolerance (req 4) ---------------------------------------------


def test_handle_output_create_race_falls_back_to_overwrite():
    connection, obj, writer = _connection(table_exists=False)
    # First write (create) raises an already-exists error; the fallback writer
    # is a fresh writeTo whose overwritePartitions must be called.
    writer.create.side_effect = AnalysisException(
        "[TABLE_OR_VIEW_ALREADY_EXISTS] Cannot create table or view db.t"
    )
    fallback_writer = _chainable_writer()
    obj.writeTo.side_effect = [writer, fallback_writer]

    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=_output_context(),
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )

    fallback_writer.overwritePartitions.assert_called_once()


def test_handle_output_create_unrelated_error_reraises():
    connection, obj, writer = _connection(table_exists=False)
    writer.create.side_effect = AnalysisException("some other unrelated failure")

    handler = SparkIcebergTypeHandler()
    with pytest.raises(AnalysisException, match="unrelated"):
        handler.handle_output(
            context=_output_context(),
            table_slice=_table_slice(),
            obj=obj,
            connection=connection,
        )


# --- read / write options (req 5) ----------------------------------------------


def test_write_options_applied():
    connection, obj, writer = _connection(table_exists=False)
    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=_output_context(
            resource_config={"write_options": {"merge-schema": "true"}}
        ),
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )
    writer.options.assert_called_once_with(**{"merge-schema": "true"})


def test_read_options_use_reader_path():
    connection = MagicMock()
    reader_df = MagicMock()
    connection.read.options.return_value.table.return_value = reader_df
    context = MagicMock()
    context.resource_config = {"read_options": {"vectorization-enabled": "false"}}

    handler = SparkIcebergTypeHandler()
    result = handler.load_input(
        context=context,
        table_slice=TableSlice(table="t", schema="db", partition_dimensions=[]),
        connection=connection,
    )

    connection.read.options.assert_called_once_with(
        **{"vectorization-enabled": "false"}
    )
    connection.read.options.return_value.table.assert_called_once_with("db.t")
    connection.sql.assert_not_called()
    assert result is reader_df


def test_read_without_options_uses_sql():
    connection = MagicMock()
    context = MagicMock()
    context.resource_config = {}

    handler = SparkIcebergTypeHandler()
    handler.load_input(
        context=context,
        table_slice=TableSlice(table="t", schema="db", partition_dimensions=[]),
        connection=connection,
    )

    connection.sql.assert_called_once()
    connection.read.options.assert_not_called()


# --- output metadata (req 8) ---------------------------------------------------


def test_handle_output_emits_metadata():
    snap_row = MagicMock()
    snap_row.asDict.return_value = {"snapshot_id": 123, "operation": "append"}
    connection, obj, _writer = _connection(table_exists=False, snapshots=[snap_row])
    context = _output_context()

    handler = SparkIcebergTypeHandler()
    handler.handle_output(
        context=context,
        table_slice=_table_slice(),
        obj=obj,
        connection=connection,
    )

    context.add_output_metadata.assert_called_once()
    metadata = context.add_output_metadata.call_args.args[0]
    assert "dagster/column_schema" in metadata
    assert "table_columns" in metadata
    schema = metadata["dagster/column_schema"].value
    assert [c.name for c in schema.columns] == ["a", "b"]
    # snapshot details merged in (stringified)
    assert metadata["snapshot_id"] == "123"
    assert metadata["operation"] == "append"
