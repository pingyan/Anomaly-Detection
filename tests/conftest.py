"""
Pytest configuration and shared fixtures for the test suite.
"""

import pytest
import logging
from pyspark.sql import SparkSession


def pytest_configure(config):
    """Configure pytest settings."""
    # Reduce logging noise during tests
    logging.getLogger("py4j").setLevel(logging.WARNING)
    logging.getLogger("pyspark").setLevel(logging.WARNING)


@pytest.fixture(scope="session")
def spark_session():
    """Create a Spark session for the entire test session."""
    spark = SparkSession.builder \
        .appName("LoginAnomalyTests") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .config("spark.ui.enabled", "false") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()
    
    # Set log level to reduce noise
    spark.sparkContext.setLogLevel("WARN")
    
    yield spark
    
    # Clean up
    spark.stop()


@pytest.fixture(autouse=True)
def cleanup_spark_context():
    """Ensure Spark context is properly cleaned up after each test."""
    yield
    # Any cleanup code can go here if needed
