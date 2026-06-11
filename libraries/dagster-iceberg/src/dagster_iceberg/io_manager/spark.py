import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

try:
    from pyspark.sql.connect.dataframe import DataFrame
    from pyspark.sql.connect.session import SparkSession
    from pyspark.sql.functions import days, hours, months
except ImportError as e:
    raise ImportError("Please install dagster-iceberg with the 'spark' extra.") from e

from dagster import (
    ConfigurableIOManagerFactory,
    MultiPartitionsDefinition,
    PartitionsDefinition,
    TimeWindow,
)
from dagster._annotations import public
from dagster._core.execution.context.input import InputContext
from dagster._core.execution.context.output import OutputContext
from dagster._core.storage.db_io_manager import (
    DbClient,
    DbIOManager,
    DbTypeHandler,
    TablePartitionDimension,
    TableSlice,
)
from pydantic import Field

from dagster_iceberg._utils import preview
from dagster_iceberg._utils.io import (
    DEFAULT_PROPERTY_NAME_PREFIX,
    build_column_schema_metadata,
    build_dagster_properties,
)

try:
    from dagster._core.definitions.partitions.schedule_type import (  # type: ignore[reportMissingImports]
        ScheduleType,
    )
except ImportError:
    from dagster._core.definitions.partition import (  # type: ignore[reportMissingImports]
        ScheduleType,
    )

# Spark Connect / Spark exceptions raised when a table is created concurrently
# between our existence check and the create commit. Collected into a tuple
# (rather than reassigning names) so import location differences across pyspark
# versions don't break type checking.
_concurrent_create_exceptions: list[type[BaseException]] = []
try:
    from pyspark.errors import AnalysisException

    _concurrent_create_exceptions.append(AnalysisException)
except ImportError:  # pragma: no cover - depends on pyspark version
    pass
try:
    from pyspark.errors.exceptions.connect import SparkConnectGrpcException

    _concurrent_create_exceptions.append(SparkConnectGrpcException)
except ImportError:  # pragma: no cover - depends on pyspark version
    pass
_CONCURRENT_CREATE_EXCEPTIONS: tuple[type[BaseException], ...] = tuple(
    _concurrent_create_exceptions
)

logger = logging.getLogger("dagster_iceberg.io_manager.spark")

# Markers that indicate a table was created concurrently between our existence
# check and the create commit. See the catch in ``handle_output``.
_TABLE_ALREADY_EXISTS_MARKERS = (
    "org.apache.iceberg.exceptions.AlreadyExistsException",
    "org.apache.iceberg.exceptions.CommitFailedException",
    "TABLE_OR_VIEW_ALREADY_EXISTS",
)

if TYPE_CHECKING:
    from pyspark.sql._typing import OptionalPrimitiveType


@preview
class SparkIcebergTypeHandler(DbTypeHandler[DataFrame]):
    """Type handler that reads and writes PySpark dataframes from and to Iceberg tables."""

    def handle_output(
        self,
        context: OutputContext,
        table_slice: TableSlice,
        obj: DataFrame,
        connection: SparkSession,
    ):
        """Writes a PySpark dataframe to an Iceberg table."""
        table_name = SparkIcebergDbClient.get_table_name(table_slice)
        table_exists = connection.catalog.tableExists(table_name)

        resource_config = context.resource_config or {}
        property_name_prefix = (
            resource_config.get("property_name_prefix") or DEFAULT_PROPERTY_NAME_PREFIX
        )
        dagster_partition_key = (
            context.partition_key if context.has_asset_partitions else None
        )
        dagster_properties = build_dagster_properties(
            dagster_run_id=context.run_id,
            dagster_partition_key=dagster_partition_key,
            property_name_prefix=property_name_prefix,
            include_partition_key=True,
        )

        # IO-manager-level default table properties merged with per-asset
        # table_properties metadata, which takes precedence on conflicts. These
        # are user properties and are never prefixed.
        definition_metadata = context.definition_metadata or {}
        user_table_properties = {
            **(resource_config.get("default_table_properties") or {}),
            **definition_metadata.get("table_properties", {}),
        }

        write_options = resource_config.get("write_options") or {}
        writer = self._base_writer(obj, table_name, dagster_properties, write_options)

        mode = "overwritePartitions" if table_exists else "create"
        if mode == "create":
            # tableProperty is only valid on create; mirror the dagster-managed
            # and user properties onto the table itself, like the pyiceberg flow.
            for key, value in {**dagster_properties, **user_table_properties}.items():
                writer = writer.tableProperty(key, str(value))
            if table_slice.partition_dimensions:
                partition_transforms = _partition_transforms(
                    context.asset_partitions_def
                )
                writer = writer.partitionedBy(
                    *[
                        partition_transform(partition_dimension.partition_expr)
                        for partition_transform, partition_dimension in zip(
                            partition_transforms, table_slice.partition_dimensions
                        )
                    ]
                )

        try:
            getattr(writer, mode)()
        except _CONCURRENT_CREATE_EXCEPTIONS as exc:
            # The table may have been created by a concurrent run between our
            # existence check and this commit. If so, fall back to overwriting
            # partitions on the now-existing table instead of failing.
            if mode == "create" and any(
                marker in str(exc) for marker in _TABLE_ALREADY_EXISTS_MARKERS
            ):
                logger.debug(
                    "Table %s was created concurrently; overwriting partitions "
                    "instead [%s]",
                    table_name,
                    exc,
                )
                # Rebuild a writer valid for an existing table (tableProperty /
                # partitionedBy are only valid on create).
                self._base_writer(
                    obj, table_name, dagster_properties, write_options
                ).overwritePartitions()
                # Surface user properties via ALTER TABLE below.
                table_exists = True
            else:
                raise

        # DataFrameWriterV2.tableProperty is only valid on create, so apply user
        # table properties to a pre-existing table via ALTER TABLE.
        if table_exists and user_table_properties:
            assignments = ", ".join(
                f"'{key}' = '{value}'" for key, value in user_table_properties.items()
            )
            connection.sql(
                f"ALTER TABLE {table_name} SET TBLPROPERTIES ({assignments})"
            )

        self._add_output_metadata(context, table_name, obj, connection)

    @staticmethod
    def _base_writer(
        obj: DataFrame,
        table_name: str,
        dagster_properties: dict[str, str],
        write_options: dict[str, Any] | None = None,
    ):
        """Build a DataFrameWriterV2 carrying dagster-managed snapshot properties.

        Used for both the initial write and the concurrent-create fallback so the
        snapshot summary always records the dagster-managed properties.
        """
        writer = obj.writeTo(table_name)
        if write_options:
            writer = writer.options(**write_options)
        for key, value in dagster_properties.items():
            writer = writer.option(f"snapshot-property.{key}", value)
        return writer

    @staticmethod
    def _add_output_metadata(
        context: OutputContext,
        table_name: str,
        obj: DataFrame,
        connection: SparkSession,
    ) -> None:
        """Emit dagster/column_schema and the latest Iceberg snapshot details."""
        column_schema = build_column_schema_metadata(
            [
                {"name": field.name, "type": field.dataType.simpleString()}
                for field in obj.schema.fields
            ]
        )
        metadata: dict = {
            # Canonical Dagster key so the UI renders the schema tab.
            "dagster/column_schema": column_schema,
            # Kept for parity with the pyiceberg flow.
            "table_columns": column_schema,
        }
        snapshots = connection.sql(
            f"SELECT * FROM {table_name}.snapshots ORDER BY committed_at DESC LIMIT 1"
        ).collect()
        if snapshots:
            metadata.update(
                {key: str(value) for key, value in snapshots[0].asDict().items()}
            )
        context.add_output_metadata(metadata)

    def _load_table(
        self,
        table_slice: TableSlice,
        connection: SparkSession,
        read_options: dict[str, Any] | None = None,
    ) -> DataFrame:
        """Reads a PySpark dataframe from an Iceberg table.

        When no read options are configured the existing SQL path is used
        unchanged. When read options are present they are applied via the
        DataFrameReader, then column projection and partition filtering are
        applied on the resulting DataFrame.
        """
        if not read_options:
            return connection.sql(
                SparkIcebergDbClient.get_select_statement(table_slice)
            )

        table_name = SparkIcebergDbClient.get_table_name(table_slice)
        df = connection.read.options(**read_options).table(table_name)
        if table_slice.columns:
            df = df.select(*table_slice.columns)
        if table_slice.partition_dimensions:
            df = df.where(_partition_where_clause(table_slice.partition_dimensions))
        return df

    def load_input(
        self,
        context: InputContext,
        table_slice: TableSlice,
        connection: SparkSession,
    ) -> DataFrame:
        """Reads a PySpark dataframe from an Iceberg table."""
        read_options = (context.resource_config or {}).get("read_options")
        return self._load_table(table_slice, connection, read_options)

    @property
    def supported_types(self) -> Sequence[type[object]]:
        return (DataFrame,)


@preview
class SparkIcebergDbClient(DbClient[SparkSession]):
    @staticmethod
    def delete_table_slice(
        context: OutputContext,
        table_slice: TableSlice,
        connection: SparkSession,
    ) -> None: ...

    @staticmethod
    def get_select_statement(table_slice: TableSlice) -> str:
        col_str = ", ".join(table_slice.columns) if table_slice.columns else "*"

        if table_slice.partition_dimensions:
            query = f"SELECT {col_str} FROM {table_slice.schema}.{table_slice.table} WHERE\n"
            return query + _partition_where_clause(table_slice.partition_dimensions)

        return f"""SELECT {col_str} FROM {table_slice.schema}.{table_slice.table}"""

    @staticmethod
    def ensure_schema_exists(
        context: OutputContext,
        table_slice: TableSlice,
        connection: SparkSession,
    ) -> None:
        """Ensures that the schema for an Iceberg table exists.

        Supports nested namespaces (e.g. ``top.nested.deep``) by creating each
        cumulative level so catalogs that require parent namespaces to exist are
        handled correctly.
        """
        prefix = f"{table_slice.database}." if table_slice.database else ""
        levels = table_slice.schema.split(".")
        for i in range(1, len(levels) + 1):
            schema_name = f"{prefix}{'.'.join(levels[:i])}"
            connection.sql(f"CREATE SCHEMA IF NOT EXISTS {schema_name}")

    @staticmethod
    @contextmanager
    def connect(
        context: OutputContext | InputContext,
        table_slice: TableSlice,
    ) -> Iterator[SparkSession]:
        builder = cast("SparkSession.Builder", SparkSession.builder)
        if context.resource_config is not None:
            if (spark_config := context.resource_config["spark_config"]) is not None:
                builder.config(
                    map=cast("dict[str, OptionalPrimitiveType]", spark_config)
                )

            if (remote_url := context.resource_config["remote_url"]) is not None:
                builder.remote(cast("str", remote_url))

        yield builder.getOrCreate()


@public
@preview
class SparkIcebergIOManager(ConfigurableIOManagerFactory):
    """An I/O manager definition that reads inputs from and writes outputs to Iceberg tables using PySpark.

    This I/O manager is only designed to work with Spark Connect.

    Example:
        .. code-block:: python

            from dagster import Definitions, asset
            from dagster_iceberg.io_manager.spark import SparkIcebergIOManager
            from pyspark.sql import SparkSession
            from pyspark.sql.connect.dataframe import DataFrame

            resources = {
                "io_manager": SparkIcebergIOManager(
                    catalog_name="test",
                    namespace="dagster",
                    remote_url="spark://localhost",
                )
            }


            @asset
            def iris_dataset() -> DataFrame:
                spark = SparkSession.builder.remote("sc://localhost").getOrCreate()
                return spark.read.csv(
                    "https://docs.dagster.io/assets/iris.csv",
                    schema=(
                        "sepal_length_cm FLOAT, "
                        "sepal_width_cm FLOAT, "
                        "petal_length_cm FLOAT, "
                        "petal_width_cm FLOAT, "
                        "species STRING"
                    ),
                )


            defs = Definitions(assets=[iris_dataset], resources=resources)

    """

    catalog_name: str
    namespace: str
    spark_config: dict[str, Any] | None = Field(default=None)
    remote_url: str | None = Field(default=None)
    property_name_prefix: str = Field(
        default=DEFAULT_PROPERTY_NAME_PREFIX,
        description="Optional prefix applied to dagster-managed table and snapshot "
        "property keys (e.g. 'dagster/' produces 'dagster/dagster-run-id'). User-supplied "
        "table properties are never prefixed. Empty by default for backward compatibility.",
    )
    default_table_properties: dict[str, Any] | None = Field(
        default=None,
        description="Default Iceberg table properties applied to every table written by"
        " this IO manager. Merged with per-asset 'table_properties' metadata, which takes"
        " precedence on conflicting keys.",
    )
    read_options: dict[str, Any] | None = Field(
        default=None,
        description="Iceberg read options passed to the Spark DataFrameReader. See "
        "<https://iceberg.apache.org/docs/latest/spark-configuration/#read-options>.",
    )
    write_options: dict[str, Any] | None = Field(
        default=None,
        description="Iceberg write options passed to the Spark DataFrameWriterV2. See "
        "<https://iceberg.apache.org/docs/latest/spark-configuration/#write-options>.",
    )

    def create_io_manager(self, context) -> DbIOManager:
        return DbIOManager(
            type_handlers=[SparkIcebergTypeHandler()],
            db_client=SparkIcebergDbClient(),
            database=self.catalog_name,
            schema=self.namespace,
            io_manager_name="SparkIcebergIOManager",
        )


def _partition_transforms(partitions_def: PartitionsDefinition) -> Sequence[Callable]:
    if isinstance(partitions_def, MultiPartitionsDefinition):
        return [
            _partition_transforms(x.partitions_def)[0]
            for x in partitions_def.partitions_defs
        ]

    schedule_type = getattr(partitions_def, "schedule_type", None)
    if schedule_type is ScheduleType.HOURLY:
        return [hours]
    if schedule_type is ScheduleType.DAILY:
        return [days]
    if schedule_type is ScheduleType.WEEKLY:
        return [days]
    if schedule_type is ScheduleType.MONTHLY:
        return [months]
    return [lambda x: x]


def _partition_where_clause(
    partition_dimensions: Sequence[TablePartitionDimension],
) -> str:
    return " AND\n".join(
        (
            _time_window_where_clause(partition_dimension)
            if isinstance(partition_dimension.partitions, TimeWindow)
            else _static_where_clause(partition_dimension)
        )
        for partition_dimension in partition_dimensions
    )


def _time_window_where_clause(table_partition: TablePartitionDimension) -> str:
    partition = cast("TimeWindow", table_partition.partitions)
    start_dt, end_dt = partition
    start_dt_str = start_dt.isoformat()
    end_dt_str = end_dt.isoformat()
    return f"""{table_partition.partition_expr} >= TIMESTAMP '{start_dt_str}' AND {table_partition.partition_expr} < TIMESTAMP '{end_dt_str}'"""


def _static_where_clause(table_partition: TablePartitionDimension) -> str:
    partitions = ", ".join(f"'{partition}'" for partition in table_partition.partitions)
    return f"""{table_partition.partition_expr} in ({partitions})"""
