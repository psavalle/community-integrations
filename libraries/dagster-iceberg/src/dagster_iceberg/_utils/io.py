from __future__ import annotations

import logging
from contextlib import contextmanager
from enum import Enum
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict
from pyiceberg import __version__ as pyiceberg_version
from pyiceberg import expressions as E
from pyiceberg import table as iceberg_table
from pyiceberg.exceptions import (
    CommitFailedException,
    NoSuchTableError,
    TableAlreadyExistsError,
)

from dagster_iceberg._utils.partitions import (
    DagsterPartitionToIcebergExpressionMapper,
    update_table_partition_spec,
)
from dagster_iceberg._utils.properties import update_table_properties
from dagster_iceberg._utils.retries import (
    IcebergOperationException,
    IcebergOperationWithRetry,
)
from dagster_iceberg._utils.schema import update_table_schema
from dagster_iceberg.version import __version__ as dagster_iceberg_version

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pyarrow as pa
    from dagster import MetadataValue
    from dagster._core.storage.db_io_manager import TablePartitionDimension, TableSlice
    from pyiceberg.catalog import Catalog
    from pyiceberg.partitioning import PartitionSpec
    from pyiceberg.schema import Schema

logger = logging.getLogger("dagster_iceberg._utils.io")

DEFAULT_PROPERTY_NAME_PREFIX: Final[str] = ""


def build_dagster_properties(
    dagster_run_id: str,
    dagster_partition_key: str | None = None,
    property_name_prefix: str = DEFAULT_PROPERTY_NAME_PREFIX,
    include_partition_key: bool = False,
) -> dict[str, str]:
    """Build the dagster-managed table/snapshot properties common to all flows.

    Returns keys ``created-by``, ``dagster-run-id``, ``pyiceberg-version`` and
    ``dagster-iceberg-version``. When ``include_partition_key`` is True and
    ``dagster_partition_key`` is not None, ``dagster-partition-key`` is also added.

    When ``property_name_prefix`` is non-empty, every key is prefixed with it
    (e.g. ``dagster/dagster-run-id``). The default empty prefix reproduces the
    historical, unprefixed property names.

    Args:
        dagster_run_id (str): Dagster run ID.
        dagster_partition_key (str | None): Dagster partition key.
        property_name_prefix (str): Optional prefix applied to every key.
        include_partition_key (bool): Whether to include ``dagster-partition-key``.

    Returns:
        dict[str, str]: The dagster-managed properties.
    """
    properties = {
        "created-by": "dagster",
        "dagster-run-id": dagster_run_id,
        "pyiceberg-version": pyiceberg_version,
        "dagster-iceberg-version": dagster_iceberg_version,
    }
    if include_partition_key and dagster_partition_key is not None:
        properties["dagster-partition-key"] = dagster_partition_key
    if property_name_prefix:
        properties = {f"{property_name_prefix}{k}": v for k, v in properties.items()}
    return properties


def build_column_schema_metadata(fields: list[dict]) -> MetadataValue:
    """Build a Dagster table-schema metadata value from a list of column dicts.

    Args:
        fields (list[dict]): A list of ``{"name": ..., "type": ...}`` dicts.

    Returns:
        MetadataValue: A ``MetadataValue.table_schema`` describing the columns.
    """
    from dagster import MetadataValue, TableColumn, TableSchema

    return MetadataValue.table_schema(
        TableSchema(
            columns=[
                TableColumn(name=str(f["name"]), type=str(f["type"])) for f in fields
            ],
        ),
    )


class WriteMode(Enum):
    append = "append"
    overwrite = "overwrite"
    upsert = "upsert"


class UpsertOptions(BaseModel):
    join_cols: list[str]
    when_matched_update_all: bool = True
    when_not_matched_insert_all: bool = True

    model_config = ConfigDict(extra="forbid", frozen=True)


DEFAULT_WRITE_MODE: Final[WriteMode] = WriteMode.overwrite
DEFAULT_PARTITION_FIELD_NAME_PREFIX: Final[str] = "part"
# Iceberg serializes commits, so concurrent writers to the same table (e.g. one
# Dagster run per partition) lose commit races and must refresh + retry. The
# default is generous so heavy partition fan-out converges instead of failing.
DEFAULT_WRITE_RETRIES: Final[int] = 10


def table_writer(
    table_slice: TableSlice,
    data: pa.Table,
    catalog: Catalog,
    schema_update_mode: str,
    partition_spec_update_mode: str,
    dagster_run_id: str,
    partition_field_name_prefix: str = DEFAULT_PARTITION_FIELD_NAME_PREFIX,
    dagster_partition_key: str | None = None,
    table_properties: dict[str, str] | None = None,
    write_mode: WriteMode = DEFAULT_WRITE_MODE,
    upsert_options: UpsertOptions | None = None,
    property_name_prefix: str = DEFAULT_PROPERTY_NAME_PREFIX,
) -> None:
    """Writes data to an iceberg table

    Args:
        table_slice (TableSlice): dagster database IO manager table slice. This
            contains information about dagster partitions.
        data (pa.Table): PyArrow table
        catalog (Catalog): PyIceberg catalogs supported by this library. See <https://py.iceberg.apache.org/configuration/#catalogs>.
        schema_update_mode (str): Whether to process schema updates on existing
            tables or error, value is either 'error' or 'update'
        partition_spec_update_mode (str): Whether to process partition spec updates on existing
            tables or error, value is either 'error' or 'update'
        dagster_run_id (str): Dagster run ID
        partition_field_name_prefix (str): Prefix to apply to the partition field names. This is required to avoid conflicts with schema field names when defining partitions using non-identity transforms in pyiceberg 0.10.0+. Defaults to 'part'.
        dagster_partition_key (str | None): Dagster partition key
        table_properties (dict[str, str] | None): Table properties
        write_mode (WriteMode): Write mode to use, e.g. append, overwrite, upsert
        upsert_options (UpsertOptions | None): Options to pass to pyiceberg's upsert operation, such as join columns and insert / update behavior
        property_name_prefix (str): Optional prefix applied to dagster-managed table and snapshot property keys (e.g. 'dagster/'). User-supplied table_properties are never prefixed.

    Raises:
        ValueError: Raised when partition dimension metadata is not set on an
            asset but the user attempts to use partitition definitions.
        ValueError: Raised when schema update mode is set to 'error' and
            asset partition definitions on an existing table do not match
            the table partition spec.
        ValueError: Raised when upsert_options are not provided when using upsert write mode
    """
    table_path = f"{table_slice.schema}.{table_slice.table}"
    snapshot_properties = build_dagster_properties(
        dagster_run_id=dagster_run_id,
        dagster_partition_key=dagster_partition_key,
        property_name_prefix=property_name_prefix,
        include_partition_key=True,
    )
    logger.debug(
        "Writing data to table %s with properties %s",
        table_path,
        snapshot_properties,
    )
    # In practice, partition_dimensions is an empty list for unpartitioned assets and not None
    #  even though it's the default value.
    partition_exprs: list[str] | None = None
    partition_dimensions: Sequence[TablePartitionDimension] | None = None
    if table_slice.partition_dimensions:
        partition_exprs = [p.partition_expr for p in table_slice.partition_dimensions]
        if any(p is None for p in partition_exprs):
            raise ValueError(
                f"Could not map partition to partition expr, got '{partition_exprs}'."
                "Did you name your partitions correctly and provided the correct"
                " 'partition_expr' in the asset metadata?",
            )
        partition_dimensions = table_slice.partition_dimensions
    logger.debug("Partition dimensions: %s", partition_dimensions)
    if partition_dimensions is not None:
        for partition_dimension in partition_dimensions:
            if partition_dimension.partition_expr not in data.schema.names:
                raise ValueError(
                    f"Could not find field '{partition_dimension.partition_expr}' "
                    "in data schema. Partition columns must be present in the data."
                )

    if table_exists(catalog, table_path):
        logger.debug("Updating existing table")
        table = catalog.load_table(table_path)
        _update_existing_table(
            table=table,
            table_slice=table_slice,
            data=data,
            schema_update_mode=schema_update_mode,
            partition_spec_update_mode=partition_spec_update_mode,
            partition_field_name_prefix=partition_field_name_prefix,
            partition_dimensions=partition_dimensions,
            table_properties=table_properties,
        )
    else:
        logger.debug("Creating new table")
        table, created = create_table(
            catalog=catalog,
            table_path=table_path,
            schema=data.schema,
            properties=(table_properties if table_properties is not None else {}),
        )
        if created:
            if partition_dimensions is not None:
                # When creating new tables with dagster partitions, we always
                # update the partition spec.
                with _tolerate_concurrent_update(table, "partition spec"):
                    update_table_partition_spec(
                        table=table,
                        table_slice=table_slice,
                        partition_spec_update_mode="update",
                        partition_field_name_prefix=partition_field_name_prefix,
                    )
        else:
            # We lost a create race: another writer created the table first.
            # Converge on the same logic as the existing-table branch.
            logger.debug("Table was created concurrently; applying updates instead")
            _update_existing_table(
                table=table,
                table_slice=table_slice,
                data=data,
                schema_update_mode=schema_update_mode,
                partition_spec_update_mode=partition_spec_update_mode,
                partition_field_name_prefix=partition_field_name_prefix,
                partition_dimensions=partition_dimensions,
                table_properties=table_properties,
            )

    row_filter: E.BooleanExpression
    if partition_dimensions is not None:
        row_filter = get_expression_row_filter(
            iceberg_table_schema=table.schema(),
            iceberg_partition_spec=table.spec(),
            dagster_partition_dimensions=partition_dimensions,
        )
    else:
        row_filter = iceberg_table.ALWAYS_TRUE

    if write_mode == WriteMode.append:
        append_to_table(table=table, data=data, snapshot_properties=snapshot_properties)
    elif write_mode == WriteMode.overwrite:
        overwrite_table(
            table=table,
            data=data,
            overwrite_filter=row_filter,
            snapshot_properties=snapshot_properties,
        )
    elif write_mode == WriteMode.upsert:
        if upsert_options is None:
            raise ValueError(
                "upsert_options must be provided when using upsert write mode"
            )
        upsert_to_table(
            table=table,
            data=data,
            upsert_options=upsert_options,
        )
    else:
        raise ValueError(f"Unexpected write mode: {write_mode}")


# Exceptions that indicate another writer concurrently mutated the table. They are
# tolerated for metadata-only updates (schema/spec/properties) because the data
# write that follows has its own retry loop and will surface genuine conflicts.
_CONCURRENT_UPDATE_EXCEPTIONS: Final = (
    CommitFailedException,
    TableAlreadyExistsError,
    IcebergOperationException,
)


@contextmanager
def _tolerate_concurrent_update(table: iceberg_table.Table, description: str):
    """Swallow concurrent-commit errors for best-effort metadata updates.

    ``ValueError`` is intentionally NOT caught: the ``schema_update_mode`` /
    ``partition_spec_update_mode`` "error" paths raise ``ValueError`` to surface
    genuine mismatches to the user, and must keep propagating.
    """
    try:
        yield
    except _CONCURRENT_UPDATE_EXCEPTIONS as exc:
        logger.warning(
            "Tolerating concurrent %s update; another writer likely won the race: %s",
            description,
            exc,
        )
        try:
            table.refresh()
        except Exception:  # noqa: BLE001 - refresh is best-effort
            logger.debug(
                "Failed to refresh table after concurrent %s update", description
            )


def _update_existing_table(
    table: iceberg_table.Table,
    table_slice: TableSlice,
    data: pa.Table,
    schema_update_mode: str,
    partition_spec_update_mode: str,
    partition_field_name_prefix: str,
    partition_dimensions: Sequence[TablePartitionDimension] | None,
    table_properties: dict[str, str] | None,
) -> None:
    """Apply schema/partition-spec/property updates to an existing table.

    Each update is best-effort with respect to concurrent writers: a commit that
    loses a race is logged and skipped (the writer that won already applied an
    equivalent change), while user-facing ``ValueError`` mismatches still raise.
    """
    num_partition_fields = len(table.spec().fields)
    logger.debug(
        "Current table version has %s partition fields",
        num_partition_fields,
    )
    # Check if schema matches. If not, update
    with _tolerate_concurrent_update(table, "schema"):
        update_table_schema(
            table=table,
            new_table_schema=data.schema,
            schema_update_mode=schema_update_mode,
        )
    # Check if partitions match. If not, update
    if (partition_dimensions is not None) or (num_partition_fields > 0):
        with _tolerate_concurrent_update(table, "partition spec"):
            update_table_partition_spec(
                # Refresh metadata just in case a partition column was dropped
                table=table.refresh(),
                table_slice=table_slice,
                partition_spec_update_mode=partition_spec_update_mode,
                partition_field_name_prefix=partition_field_name_prefix,
            )
    if table_properties is not None:
        with _tolerate_concurrent_update(table, "properties"):
            update_table_properties(
                table=table,
                current_table_properties=table.properties,
                new_table_properties=table_properties,
            )


def get_expression_row_filter(
    iceberg_table_schema: Schema,
    iceberg_partition_spec: PartitionSpec,
    dagster_partition_dimensions: Sequence[TablePartitionDimension],
) -> E.BooleanExpression:
    """Construct an iceberg row filter based on dagster partition dimensions
    that can be used to overwrite those specific rows in the iceberg table."""
    partition_filters = DagsterPartitionToIcebergExpressionMapper(
        partition_dimensions=dagster_partition_dimensions,
        table_schema=iceberg_table_schema,
        table_partition_spec=iceberg_partition_spec,
    ).partition_dimensions_to_filters()
    return (
        E.And(*partition_filters)
        if len(partition_filters) > 1
        else partition_filters[0]
    )


def table_exists(catalog: Catalog, table_path: str) -> bool:
    """Checks if a table exists in the iceberg catalog

    NB: This is custom logic because for some reason, the PyIceberg REST implementation
    doesn't seem to work properly for catalog.table_exists(table_path). This is a workaround
    so that users don't run into strange issues when updating an existing table.

    Args:
        catalog (Catalog): PyIceberg catalogs supported by this library
        table_path (str): Table path

    Returns:
        bool: True if the table exists, False otherwise
    """
    try:
        catalog.load_table(table_path)
        return True
    except NoSuchTableError:
        return False


def create_table(
    catalog: Catalog,
    table_path: str,
    schema: pa.Schema,
    properties: dict[str, str],
) -> tuple[iceberg_table.Table, bool]:
    """Creates an iceberg table, tolerating concurrent creation.

    Only ``CommitFailedException`` is retried. ``TableAlreadyExistsError`` means a
    concurrent writer created the table first; rather than failing (retrying a
    create that can never succeed), we load and return the existing table.

    Args:
        catalog (Catalog): PyIceberg catalogs supported by this library. See <https://py.iceberg.apache.org/configuration/#catalogs>.
        table_path (str): Table path
        schema (pa.Schema): PyArrow schema
        properties (Dict[str, str]): Table properties

    Returns:
        tuple[Table, bool]: The table and whether this call actually created it
            (``False`` if it was created concurrently by another writer).
    """
    try:
        IcebergCreateTableWithRetry(catalog=catalog).execute(
            retries=3,
            exception_types=CommitFailedException,
            table_path=table_path,
            schema=schema,
            properties=properties,
        )
    except (TableAlreadyExistsError, IcebergOperationException) as exc:
        logger.warning(
            "Table %s was created concurrently; loading the existing table: %s",
            table_path,
            exc,
        )
        return catalog.load_table(table_path), False
    return catalog.load_table(table_path), True


class IcebergCreateTableWithRetry(IcebergOperationWithRetry):
    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def refresh(self):
        """Not using this method because we don't have a table to refresh"""

    def operation(self, table_path: str, schema: pa.Schema, properties: dict[str, str]):
        self.catalog.create_table(
            table_path,
            schema=schema,
            properties=properties,
        )


def overwrite_table(
    table: iceberg_table.Table,
    data: pa.Table,
    overwrite_filter: E.BooleanExpression | str,
    snapshot_properties: dict[str, str] | None = None,
):
    """Overwrites an iceberg table and retries on failure

    NB: This will be added in PyIceberg 0.8.0 or 0.9.0. This implementation is based
        on https://github.com/apache/iceberg-python/issues/269 and https://github.com/apache/iceberg-python/pull/330

    Args:
        table (table.Table): Iceberg table
        df (pa.Table): Data to write to the table
        overwrite_filter (Union[E.BooleanExpression, str]): Filter to apply to the overwrite operation

    Raises:
        RetryError: Raised when the commit fails after the maximum number of retries
    """
    IcebergTableOverwriterWithRetry(table=table).execute(
        retries=DEFAULT_WRITE_RETRIES,
        exception_types=CommitFailedException,
        data=data,
        overwrite_filter=overwrite_filter,
        snapshot_properties=snapshot_properties,
    )


def append_to_table(
    table: iceberg_table.Table,
    data: pa.Table,
    snapshot_properties: dict[str, str] | None = None,
):
    IcebergTableAppenderWithRetry(table=table).execute(
        retries=DEFAULT_WRITE_RETRIES,
        exception_types=CommitFailedException,
        data=data,
        snapshot_properties=snapshot_properties,
    )


def upsert_to_table(
    table: iceberg_table.Table,
    data: pa.Table,
    upsert_options: UpsertOptions,
):
    """Upserts data to an iceberg table and retries on failure

    Args:
        table (table.Table): Iceberg table
        data (pa.Table): Data to upsert to the table
        upsert_options (UpsertOptions): Upsert options with join columns and any overrides for upsert action conditions

    Raises:
        RetryError: Raised when the commit fails after the maximum number of retries
    """
    IcebergTableUpserterWithRetry(table=table).execute(
        retries=DEFAULT_WRITE_RETRIES,
        exception_types=CommitFailedException,
        data=data,
        upsert_options=upsert_options,
    )


class IcebergTableAppenderWithRetry(IcebergOperationWithRetry):
    def operation(
        self,
        data: pa.Table,
        snapshot_properties: dict[str, str] | None = None,
    ):
        if snapshot_properties is None:
            snapshot_properties = {}
        self.logger.debug("Appending to table")
        self.table.append(
            df=data,
            snapshot_properties=snapshot_properties,
        )


class IcebergTableOverwriterWithRetry(IcebergOperationWithRetry):
    def operation(
        self,
        data: pa.Table,
        overwrite_filter: E.BooleanExpression | str,
        snapshot_properties: dict[str, str] | None = None,
    ):
        self.logger.debug("Overwriting table with filter: %s", overwrite_filter)
        self.table.overwrite(
            df=data,
            overwrite_filter=overwrite_filter,
            snapshot_properties=(
                snapshot_properties if snapshot_properties is not None else {}
            ),
        )


class IcebergTableUpserterWithRetry(IcebergOperationWithRetry):
    def operation(
        self,
        data: pa.Table,
        upsert_options: UpsertOptions,
    ):
        self.logger.debug(
            "Upserting to table with join_cols=%s, when_matched_update_all=%s, when_not_matched_insert_all=%s",
            upsert_options.join_cols,
            upsert_options.when_matched_update_all,
            upsert_options.when_not_matched_insert_all,
        )

        self.table.upsert(
            df=data,
            join_cols=upsert_options.join_cols,
            when_matched_update_all=upsert_options.when_matched_update_all,
            when_not_matched_insert_all=upsert_options.when_not_matched_insert_all,
        )
