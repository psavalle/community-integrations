from dagster import MetadataValue, TableSchema
from pyiceberg import __version__ as pyiceberg_version

from dagster_iceberg._utils.io import (
    build_column_schema_metadata,
    build_dagster_properties,
)
from dagster_iceberg.version import __version__ as dagster_iceberg_version


def test_build_dagster_properties_default_no_prefix():
    props = build_dagster_properties(dagster_run_id="run-123")
    assert props == {
        "created-by": "dagster",
        "dagster-run-id": "run-123",
        "pyiceberg-version": pyiceberg_version,
        "dagster-iceberg-version": dagster_iceberg_version,
    }


def test_build_dagster_properties_with_prefix():
    props = build_dagster_properties(
        dagster_run_id="run-123", property_name_prefix="dagster/"
    )
    assert props == {
        "dagster/created-by": "dagster",
        "dagster/dagster-run-id": "run-123",
        "dagster/pyiceberg-version": pyiceberg_version,
        "dagster/dagster-iceberg-version": dagster_iceberg_version,
    }


def test_build_dagster_properties_includes_partition_key():
    props = build_dagster_properties(
        dagster_run_id="run-123",
        dagster_partition_key="2023-01-01",
        include_partition_key=True,
    )
    assert props["dagster-partition-key"] == "2023-01-01"


def test_build_dagster_properties_omits_partition_key_when_not_requested():
    props = build_dagster_properties(
        dagster_run_id="run-123",
        dagster_partition_key="2023-01-01",
        include_partition_key=False,
    )
    assert "dagster-partition-key" not in props


def test_build_dagster_properties_omits_partition_key_when_none():
    props = build_dagster_properties(
        dagster_run_id="run-123",
        dagster_partition_key=None,
        include_partition_key=True,
    )
    assert "dagster-partition-key" not in props


def test_build_dagster_properties_partition_key_is_prefixed():
    props = build_dagster_properties(
        dagster_run_id="run-123",
        dagster_partition_key="2023-01-01",
        property_name_prefix="dagster/",
        include_partition_key=True,
    )
    assert props["dagster/dagster-partition-key"] == "2023-01-01"


def test_build_column_schema_metadata():
    fields = [
        {"name": "col1", "type": "string"},
        {"name": "col2", "type": "int32"},
    ]
    metadata = build_column_schema_metadata(fields)
    assert isinstance(metadata, MetadataValue)
    schema = metadata.value
    assert isinstance(schema, TableSchema)
    assert [c.name for c in schema.columns] == ["col1", "col2"]
    assert [c.type for c in schema.columns] == ["string", "int32"]
