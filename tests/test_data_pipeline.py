import pytest
from src.data.sql_queries import BUREAU_AGG_QUERY, PREV_APP_AGG_QUERY, MAIN_JOIN_QUERY

def test_queries_are_not_empty():
    """Ensure SQL query constants are populated."""
    assert len(BUREAU_AGG_QUERY) > 10
    assert len(PREV_APP_AGG_QUERY) > 10
    assert len(MAIN_JOIN_QUERY) > 10

def test_query_logic():
    """Ensure the main query performs the expected joins."""
    assert "LEFT JOIN bureau_agg" in MAIN_JOIN_QUERY
    assert "LEFT JOIN prev_app_agg" in MAIN_JOIN_QUERY
