"""
Tests for data quality validation module.
"""

import pytest
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, TimestampType

from ..validation.data_quality import DataQualityValidator, validate_pydantic_model
from ..models.data_models import RawLoginEvent


@pytest.fixture(scope="module")
def spark():
    """Create Spark session for testing."""
    spark = SparkSession.builder \
        .appName("TestDataQuality") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    yield spark
    spark.stop()


@pytest.fixture
def validator(spark):
    """Create data quality validator."""
    return DataQualityValidator(spark)


@pytest.fixture
def valid_data(spark):
    """Create valid test data."""
    schema = StructType([
        StructField("timestamp", TimestampType(), False),
        StructField("organization_id", StringType(), False),
        StructField("user_id", StringType(), False),
        StructField("user_agent", StringType(), False),
        StructField("remote_addr", StringType(), False),
        StructField("login_type", StringType(), False),
        StructField("user_type", StringType(), False),
        StructField("result_code", StringType(), False),
        StructField("log_record_type", StringType(), False),
        StructField("sid_hash", StringType(), True),
        StructField("login_url", StringType(), True),
        StructField("uri", StringType(), True),
        StructField("browser_id", StringType(), True),
        StructField("login_sub_type", StringType(), True)
    ])
    
    base_time = datetime.now() - timedelta(hours=1)
    data = []
    
    for i in range(50):
        data.append((
            base_time + timedelta(minutes=i),
            f"00D000000000{i:03d}EAA",
            f"005000000000{i:03d}AAA",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            f"192.168.1.{i % 255}",
            "i",
            "STANDARD",
            "0",
            "L",
            f"sid_hash_{i}",
            "login.salesforce.com",
            "/login",
            f"browser_{i}",
            None
        ))
    
    return spark.createDataFrame(data, schema)


@pytest.fixture
def invalid_data(spark):
    """Create invalid test data for testing validation."""
    schema = StructType([
        StructField("timestamp", TimestampType(), True),
        StructField("organization_id", StringType(), True),
        StructField("user_id", StringType(), True),
        StructField("user_agent", StringType(), True),
        StructField("remote_addr", StringType(), True),
        StructField("login_type", StringType(), True),
        StructField("user_type", StringType(), True),
        StructField("result_code", StringType(), True),
        StructField("log_record_type", StringType(), True)
    ])
    
    # Create data with various issues
    data = [
        # Missing timestamp
        (None, "00D000000000001EAA", "005000000000001AAA", "Mozilla/5.0", "192.168.1.1", "i", "STANDARD", "0", "L"),
        # Invalid org ID format
        (datetime.now(), "INVALID_ORG_ID", "005000000000002AAA", "Mozilla/5.0", "192.168.1.2", "i", "STANDARD", "0", "L"),
        # Invalid user ID format  
        (datetime.now(), "00D000000000003EAA", "INVALID_USER_ID", "Mozilla/5.0", "192.168.1.3", "i", "STANDARD", "0", "L"),
        # Invalid IP address
        (datetime.now(), "00D000000000004EAA", "005000000000004AAA", "Mozilla/5.0", "999.999.999.999", "i", "STANDARD", "0", "L"),
        # Invalid login type
        (datetime.now(), "00D000000000005EAA", "005000000000005AAA", "Mozilla/5.0", "192.168.1.5", "INVALID", "STANDARD", "0", "L"),
        # Invalid user type
        (datetime.now(), "00D000000000006EAA", "005000000000006AAA", "Mozilla/5.0", "192.168.1.6", "i", "INVALID", "0", "L"),
        # Future timestamp
        (datetime.now() + timedelta(days=1), "00D000000000007EAA", "005000000000007AAA", "Mozilla/5.0", "192.168.1.7", "i", "STANDARD", "0", "L"),
        # Empty user agent
        (datetime.now(), "00D000000000008EAA", "005000000000008AAA", "", "192.168.1.8", "i", "STANDARD", "0", "L")
    ]
    
    return spark.createDataFrame(data, schema)


class TestDataQualityValidator:
    """Test cases for Data Quality Validator."""
    
    def test_initialization(self, spark):
        """Test validator initialization."""
        validator = DataQualityValidator(spark)
        
        assert validator.spark == spark
        assert validator.expected_schema is not None
        assert len(validator.expected_schema.fields) > 0
    
    def test_validate_valid_dataframe(self, validator, valid_data):
        """Test validation of valid DataFrame."""
        report = validator.validate_dataframe(valid_data)
        
        # Check report structure
        assert report.total_records == 50
        assert report.valid_records > 0
        assert report.completeness_score > 0.8
        assert report.validity_score > 0.8
        assert report.consistency_score > 0.8
        
        # Should have minimal issues
        assert len(report.quality_issues) < 5
    
    def test_validate_invalid_dataframe(self, validator, invalid_data):
        """Test validation of invalid DataFrame."""
        report = validator.validate_dataframe(invalid_data)
        
        # Check that issues were detected
        assert report.total_records == 8
        assert report.invalid_records > 0
        assert report.validity_score < 0.8
        
        # Should have multiple quality issues
        assert len(report.quality_issues) > 0
        
        # Check specific issue detection
        issues_text = " ".join(report.quality_issues)
        assert "invalid_ip_addresses" in issues_text or "invalid_organization_ids" in issues_text
    
    def test_validate_empty_dataframe(self, validator, spark):
        """Test validation of empty DataFrame."""
        empty_schema = StructType([
            StructField("timestamp", TimestampType(), False),
            StructField("organization_id", StringType(), False)
        ])
        empty_df = spark.createDataFrame([], empty_schema)
        
        report = validator.validate_dataframe(empty_df)
        
        assert report.total_records == 0
        assert report.valid_records == 0
        assert report.invalid_records == 0
        assert "No data found" in report.quality_issues[0]
    
    def test_schema_validation(self, validator, spark):
        """Test schema validation functionality."""
        # Create DataFrame with wrong schema
        wrong_schema = StructType([
            StructField("wrong_field", StringType(), False)
        ])
        wrong_df = spark.createDataFrame([("test",)], wrong_schema)
        
        issues = validator._validate_schema(wrong_df)
        
        assert len(issues) > 0
        assert any("Missing required field" in issue for issue in issues)
    
    def test_completeness_validation(self, validator, spark):
        """Test completeness validation."""
        # Create data with missing values
        schema = StructType([
            StructField("timestamp", TimestampType(), True),
            StructField("organization_id", StringType(), True)
        ])
        
        data = [
            (datetime.now(), "00D000000000001EAA"),
            (None, "00D000000000002EAA"),  # Missing timestamp
            (datetime.now(), None)  # Missing org ID
        ]
        
        df = spark.createDataFrame(data, schema)
        completeness_metrics = validator._validate_completeness(df)
        
        assert "timestamp" in completeness_metrics
        assert "organization_id" in completeness_metrics
        assert completeness_metrics["timestamp"] == 1  # One missing timestamp
        assert completeness_metrics["organization_id"] == 1  # One missing org ID
    
    def test_format_validation(self, validator, spark):
        """Test format validation."""
        schema = StructType([
            StructField("timestamp", TimestampType(), False),
            StructField("organization_id", StringType(), False),
            StructField("user_id", StringType(), False),
            StructField("user_agent", StringType(), False),
            StructField("remote_addr", StringType(), False)
        ])
        
        data = [
            (datetime.now(), "INVALID_ORG", "INVALID_USER", "short", "999.999.999.999"),
            (datetime.now() + timedelta(days=1), "00D000000000001EAA", "005000000000001AAA", "Valid User Agent", "192.168.1.1")
        ]
        
        df = spark.createDataFrame(data, schema)
        format_metrics = validator._validate_formats(df)
        
        assert format_metrics["invalid_ip_addresses"] == 1
        assert format_metrics["invalid_organization_ids"] == 1
        assert format_metrics["invalid_user_ids"] == 1
        assert format_metrics["invalid_user_agents"] == 1
        assert format_metrics["future_timestamps"] == 1
    
    def test_business_rules_validation(self, validator, spark):
        """Test business rules validation."""
        schema = StructType([
            StructField("timestamp", TimestampType(), False),
            StructField("login_type", StringType(), False),
            StructField("user_type", StringType(), False),
            StructField("log_record_type", StringType(), False)
        ])
        
        old_date = datetime.now() - timedelta(days=400)  # Very old
        data = [
            (datetime.now(), "INVALID_LOGIN", "INVALID_USER", "INVALID_LOG"),
            (old_date, "i", "STANDARD", "L")
        ]
        
        df = spark.createDataFrame(data, schema)
        business_metrics = validator._validate_business_rules(df)
        
        assert business_metrics["invalid_login_types"] == 1
        assert business_metrics["invalid_user_types"] == 1
        assert business_metrics["invalid_log_record_types"] == 1
        assert business_metrics["very_old_timestamps"] == 1
    
    def test_consistency_validation(self, validator, spark):
        """Test consistency validation."""
        schema = StructType([
            StructField("timestamp", TimestampType(), False),
            StructField("user_id", StringType(), False),
            StructField("remote_addr", StringType(), False),
            StructField("user_type", StringType(), False)
        ])
        
        base_time = datetime.now()
        data = [
            # Duplicate event
            (base_time, "005000000000001AAA", "192.168.1.1", "STANDARD"),
            (base_time, "005000000000001AAA", "192.168.1.1", "STANDARD"),
            # Inconsistent user type for same user
            (base_time + timedelta(minutes=1), "005000000000002AAA", "192.168.1.2", "STANDARD"),
            (base_time + timedelta(minutes=2), "005000000000002AAA", "192.168.1.3", "GUEST")
        ]
        
        df = spark.createDataFrame(data, schema)
        consistency_metrics = validator._validate_consistency(df)
        
        # Note: The exact counts may vary based on groupBy behavior
        assert "duplicate_events" in consistency_metrics
        assert "inconsistent_user_types" in consistency_metrics
    
    def test_count_valid_records(self, validator, valid_data, invalid_data):
        """Test valid record counting."""
        valid_count = validator._count_valid_records(valid_data)
        invalid_count = validator._count_valid_records(invalid_data)
        
        assert valid_count == valid_data.count()  # All valid data should pass
        assert invalid_count < invalid_data.count()  # Some invalid data should fail
    
    def test_generate_recommendations(self, validator):
        """Test recommendation generation."""
        # Test with various quality issues
        quality_issues = [
            "Missing required field: timestamp",
            "invalid_ip_addresses: 5 records",
            "invalid_organization_ids: 3 records",
            "duplicate_events: 2 records",
            "high missing value rate in user_agent: 150 records"
        ]
        
        recommendations = validator._generate_recommendations(quality_issues)
        
        assert len(recommendations) > 0
        assert any("missing required fields" in rec.lower() for rec in recommendations)
        assert any("ip address" in rec.lower() for rec in recommendations)
        assert any("deduplication" in rec.lower() for rec in recommendations)


class TestPydanticValidation:
    """Test Pydantic model validation."""
    
    def test_valid_login_event(self):
        """Test validation of valid login event."""
        valid_data = {
            "timestamp": datetime.now(),
            "organization_id": "00D000000000001EAA",
            "user_id": "005000000000001AAA",
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "remote_addr": "192.168.1.1",
            "login_type": "i",
            "user_type": "STANDARD",
            "result_code": "0",
            "log_record_type": "L"
        }
        
        is_valid, error = validate_pydantic_model(valid_data)
        assert is_valid
        assert error is None
    
    def test_invalid_login_event(self):
        """Test validation of invalid login event."""
        invalid_data = {
            "timestamp": "not_a_datetime",
            "organization_id": "INVALID_ID",
            "user_id": "INVALID_ID",
            "user_agent": "",
            "remote_addr": "999.999.999.999",
            "login_type": "INVALID",
            "user_type": "INVALID",
            "result_code": "0",
            "log_record_type": "INVALID"
        }
        
        is_valid, error = validate_pydantic_model(invalid_data)
        assert not is_valid
        assert error is not None
        assert len(error) > 0
    
    def test_missing_required_fields(self):
        """Test validation with missing required fields."""
        incomplete_data = {
            "timestamp": datetime.now(),
            "organization_id": "00D000000000001EAA"
            # Missing other required fields
        }
        
        is_valid, error = validate_pydantic_model(incomplete_data)
        assert not is_valid
        assert error is not None
    
    def test_future_timestamp_validation(self):
        """Test validation of future timestamps."""
        future_data = {
            "timestamp": datetime.now() + timedelta(days=1),
            "organization_id": "00D000000000001EAA",
            "user_id": "005000000000001AAA",
            "user_agent": "Mozilla/5.0",
            "remote_addr": "192.168.1.1",
            "login_type": "i",
            "user_type": "STANDARD",
            "result_code": "0",
            "log_record_type": "L"
        }
        
        is_valid, error = validate_pydantic_model(future_data)
        assert not is_valid
        assert "future" in error.lower()
    
    def test_ip_address_validation(self):
        """Test IP address format validation."""
        invalid_ip_data = {
            "timestamp": datetime.now(),
            "organization_id": "00D000000000001EAA",
            "user_id": "005000000000001AAA",
            "user_agent": "Mozilla/5.0",
            "remote_addr": "not_an_ip",
            "login_type": "i",
            "user_type": "STANDARD",
            "result_code": "0",
            "log_record_type": "L"
        }
        
        is_valid, error = validate_pydantic_model(invalid_ip_data)
        assert not is_valid
        assert "ip address" in error.lower()
    
    def test_salesforce_id_validation(self):
        """Test Salesforce ID format validation."""
        invalid_id_data = {
            "timestamp": datetime.now(),
            "organization_id": "INVALID_ORG_ID",
            "user_id": "INVALID_USER_ID",
            "user_agent": "Mozilla/5.0",
            "remote_addr": "192.168.1.1",
            "login_type": "i",
            "user_type": "STANDARD",
            "result_code": "0",
            "log_record_type": "L"
        }
        
        is_valid, error = validate_pydantic_model(invalid_id_data)
        assert not is_valid
        assert "salesforce id" in error.lower()
