"""Concurrency tests for ``table_writer``.

Multiple Dagster runs (e.g. one per partition) can race to create the same table
or to update its schema/spec/properties. These tests spawn several OS processes
that hit the same postgres-backed catalog + file warehouse concurrently and assert
the writes converge without raising.

``Catalog`` is not picklable, so each worker is a module-level function that rebuilds
the catalog from the picklable ``catalog_config_properties`` dict.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import MagicMock
from uuid import uuid4

import pyarrow as pa
import pytest
from dagster._core.storage.db_io_manager import TablePartitionDimension, TableSlice
from pyiceberg.catalog import load_catalog
from pyiceberg.exceptions import TableAlreadyExistsError

from dagster_iceberg._utils import io


def _create_worker(
    catalog_name: str,
    props: dict[str, str],
    schema: str,
    table: str,
    run_id: str,
) -> bool:
    catalog = load_catalog(name=catalog_name, **props)
    data = pa.table({"value": [1.0, 2.0, 3.0]})
    io.table_writer(
        table_slice=TableSlice(table=table, schema=schema, partition_dimensions=[]),
        data=data,
        catalog=catalog,
        schema_update_mode="update",
        partition_spec_update_mode="update",
        dagster_run_id=run_id,
        write_mode=io.WriteMode.append,
    )
    return True


def _partition_worker(
    catalog_name: str,
    props: dict[str, str],
    schema: str,
    table: str,
    category: str,
    run_id: str,
) -> str:
    catalog = load_catalog(name=catalog_name, **props)
    data = pa.table({"category": [category] * 5, "value": [float(i) for i in range(5)]})
    io.table_writer(
        table_slice=TableSlice(
            table=table,
            schema=schema,
            partition_dimensions=[TablePartitionDimension("category", [category])],
        ),
        data=data,
        catalog=catalog,
        schema_update_mode="update",
        partition_spec_update_mode="update",
        dagster_run_id=run_id,
        write_mode=io.WriteMode.overwrite,
    )
    return category


@pytest.mark.slow
def test_concurrent_create_same_table(
    namespace: str,
    catalog_name: str,
    catalog_config_properties: dict[str, str],
):
    """Several workers race to create + append to the same new table."""
    table_ = "concurrent_create"
    identifier_ = f"{namespace}.{table_}"
    n_workers = 4

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(
                _create_worker,
                catalog_name,
                catalog_config_properties,
                namespace,
                table_,
                str(uuid4()),
            )
            for _ in range(n_workers)
        ]
        results = [f.result() for f in futures]

    assert all(results)
    catalog = load_catalog(name=catalog_name, **catalog_config_properties)
    assert catalog.table_exists(identifier_)
    table = catalog.load_table(identifier_)
    # Every worker appended 3 rows; all appends must be present.
    assert len(table.scan().to_arrow()) == n_workers * 3


@pytest.mark.slow
def test_concurrent_partition_writes(
    namespace: str,
    catalog_name: str,
    catalog_config_properties: dict[str, str],
):
    """Workers each overwrite a distinct partition of the same table."""
    table_ = "concurrent_partitions"
    identifier_ = f"{namespace}.{table_}"
    categories = ["A", "B", "C", "D"]

    with ProcessPoolExecutor(max_workers=len(categories)) as executor:
        futures = [
            executor.submit(
                _partition_worker,
                catalog_name,
                catalog_config_properties,
                namespace,
                table_,
                category,
                str(uuid4()),
            )
            for category in categories
        ]
        results = sorted(f.result() for f in futures)

    assert results == categories
    catalog = load_catalog(name=catalog_name, **catalog_config_properties)
    table = catalog.load_table(identifier_)
    result = table.scan().to_arrow().to_pydict()
    # Each partition contributes 5 rows; none should clobber another.
    assert len(result["value"]) == len(categories) * 5
    assert set(result["category"]) == set(categories)


def test_create_table_tolerates_already_exists():
    """A concurrent create that raises TableAlreadyExistsError loads the table."""
    catalog = MagicMock()
    catalog.create_table.side_effect = TableAlreadyExistsError("already exists")
    sentinel = MagicMock()
    catalog.load_table.return_value = sentinel

    table, created = io.create_table(
        catalog=catalog,
        table_path="ns.tbl",
        schema=MagicMock(),
        properties={},
    )

    assert table is sentinel
    assert created is False
