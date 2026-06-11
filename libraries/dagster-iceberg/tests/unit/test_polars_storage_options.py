"""Unit tests for translating PyIceberg S3 options to Polars object-store options."""

from types import SimpleNamespace

import pytest

from dagster_iceberg.io_manager.polars import _get_polars_storage_options


def _table_with_properties(properties: dict) -> SimpleNamespace:
    """Build a stand-in for a pyiceberg Table exposing ``table.io.properties``."""
    return SimpleNamespace(io=SimpleNamespace(properties=properties))


def test_existing_s3_mappings_unchanged():
    table = _table_with_properties(
        {
            "s3.access-key-id": "AKIA",
            "s3.secret-access-key": "secret",
            "s3.session-token": "token",
            "s3.endpoint": "http://localhost:9000",
            "s3.region": "eu-west-1",
        }
    )
    options = _get_polars_storage_options(table)
    assert options["aws_access_key_id"] == "AKIA"
    assert options["aws_secret_access_key"] == "secret"
    assert options["aws_session_token"] == "token"
    assert options["aws_endpoint_url"] == "http://localhost:9000"
    assert options["aws_region"] == "eu-west-1"
    # endpoint implies allow-http
    assert options["aws_allow_http"] == "true"


@pytest.mark.parametrize("value", [True, "true", "True", "1"])
def test_force_virtual_addressing_truthy(value):
    table = _table_with_properties({"s3.force-virtual-addressing": value})
    options = _get_polars_storage_options(table)
    assert options["aws_virtual_hosted_style_request"] == "true"


@pytest.mark.parametrize("value", [False, "false", "False", "0"])
def test_force_virtual_addressing_falsy(value):
    table = _table_with_properties({"s3.force-virtual-addressing": value})
    options = _get_polars_storage_options(table)
    assert options["aws_virtual_hosted_style_request"] == "false"


def test_retry_strategy_impl_is_skipped(caplog):
    table = _table_with_properties(
        {"s3.retry-strategy-impl": "my.module.CustomS3RetryStrategy"}
    )
    with caplog.at_level("DEBUG"):
        options = _get_polars_storage_options(table)
    # No object-store equivalent, so nothing is forwarded.
    assert options is None
    assert any("retry-strategy-impl" in r.message for r in caplog.records)


def test_no_properties_returns_none():
    table = _table_with_properties({})
    assert _get_polars_storage_options(table) is None
