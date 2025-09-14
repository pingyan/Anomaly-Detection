"""
Data quality validation module for login anomaly detection.
Provides comprehensive data quality checks using PySpark and Pydantic.
"""

from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col, count, sum as spark_sum, when, isnan, isnull, 
    stddev, mean, min as spark_min, max as spark_max,
    regexp_extract, length, split, size
)
from pyspark.sql.types import StructType, StructField, StringType, TimestampType, IntegerType

from ..models.data_models import DataQualityReport, RawLoginEvent


class DataQualityValidator:
    """
    Comprehensive data quality validation for login event data.
    """
    
    def __init__(self, spark: SparkSession):
        """
        Initialize the data quality validator.
        
        Args:
            spark: SparkSession instance
        """
        self.spark = spark
        self.logger = logging.getLogger(__name__)
        
        # Define expected schema
        self.expected_schema = StructType([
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
    
    def validate_dataframe(self, df: DataFrame) -> DataQualityReport:
        """
        Perform comprehensive data quality validation on a DataFrame.
        
        Args:
            df: Input DataFrame to validate
            
        Returns:
            DataQualityReport with detailed quality metrics
        """
        self.logger.info("Starting comprehensive data quality validation")
        
        # Basic counts
        total_records = df.count()
        
        if total_records == 0:
            return DataQualityReport(
                total_records=0,
                valid_records=0,
                invalid_records=0,
                completeness_score=0.0,
                validity_score=0.0,
                consistency_score=0.0,
                quality_issues=["No data found in DataFrame"],
                recommendations=["Check data source and loading process"]
            )
        
        # Schema validation
        schema_issues = self._validate_schema(df)
        
        # Completeness validation
        completeness_metrics = self._validate_completeness(df)
        
        # Format validation
        format_metrics = self._validate_formats(df)
        
        # Business rule validation
        business_rule_metrics = self._validate_business_rules(df)
        
        # Consistency validation
        consistency_metrics = self._validate_consistency(df)
        
        # Outlier detection
        outlier_metrics = self._detect_outliers(df)
        
        # Calculate overall scores
        completeness_score = self._calculate_completeness_score(completeness_metrics)
        validity_score = self._calculate_validity_score(format_metrics, business_rule_metrics)
        consistency_score = self._calculate_consistency_score(consistency_metrics)
        
        # Count valid records (records that pass all validations)
        valid_records = self._count_valid_records(df)
        invalid_records = total_records - valid_records
        
        # Generate quality issues and recommendations
        quality_issues = self._generate_quality_issues(
            schema_issues, completeness_metrics, format_metrics, 
            business_rule_metrics, consistency_metrics, outlier_metrics
        )
        recommendations = self._generate_recommendations(quality_issues)
        
        return DataQualityReport(
            total_records=total_records,
            valid_records=valid_records,
            invalid_records=invalid_records,
            completeness_score=completeness_score,
            validity_score=validity_score,
            consistency_score=consistency_score,
            missing_fields=completeness_metrics,
            invalid_formats=format_metrics,
            outliers=outlier_metrics,
            quality_issues=quality_issues,
            recommendations=recommendations
        )
    
    def _validate_schema(self, df: DataFrame) -> List[str]:
        """Validate DataFrame schema against expected schema."""
        issues = []
        df_fields = {field.name: field.dataType for field in df.schema.fields}
        expected_fields = {field.name: field.dataType for field in self.expected_schema.fields}
        
        # Check for missing required fields
        for field_name, field_type in expected_fields.items():
            if field_name not in df_fields:
                issues.append(f"Missing required field: {field_name}")
            elif df_fields[field_name] != field_type:
                issues.append(f"Field {field_name} has incorrect type: {df_fields[field_name]} (expected: {field_type})")
        
        # Check for unexpected fields
        for field_name in df_fields:
            if field_name not in expected_fields:
                issues.append(f"Unexpected field found: {field_name}")
        
        return issues
    
    def _validate_completeness(self, df: DataFrame) -> Dict[str, int]:
        """Validate data completeness (missing values)."""
        completeness_metrics = {}
        
        for field in df.schema.fields:
            field_name = field.name
            null_count = df.filter(col(field_name).isNull() | (col(field_name) == "")).count()
            completeness_metrics[field_name] = null_count
        
        return completeness_metrics
    
    def _validate_formats(self, df: DataFrame) -> Dict[str, int]:
        """Validate data formats and patterns."""
        format_metrics = {}
        
        # IP address format validation
        invalid_ips = df.filter(
            ~col("remote_addr").rlike(r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$")
        ).count()
        format_metrics["invalid_ip_addresses"] = invalid_ips
        
        # Salesforce ID format validation
        invalid_org_ids = df.filter(
            ~col("organization_id").rlike(r"^00D[a-zA-Z0-9]{12,15}$")
        ).count()
        format_metrics["invalid_organization_ids"] = invalid_org_ids
        
        invalid_user_ids = df.filter(
            ~col("user_id").rlike(r"^005[a-zA-Z0-9]{12,15}$")
        ).count()
        format_metrics["invalid_user_ids"] = invalid_user_ids
        
        # User agent length validation
        invalid_user_agents = df.filter(
            (length(col("user_agent")) < 10) | (length(col("user_agent")) > 2000)
        ).count()
        format_metrics["invalid_user_agents"] = invalid_user_agents
        
        # Timestamp validation (not in future)
        future_timestamps = df.filter(
            col("timestamp") > datetime.utcnow()
        ).count()
        format_metrics["future_timestamps"] = future_timestamps
        
        return format_metrics
    
    def _validate_business_rules(self, df: DataFrame) -> Dict[str, int]:
        """Validate business logic rules."""
        business_metrics = {}
        
        # Valid login types
        valid_login_types = ["i", "A", "R", "r", "k", "o"]
        invalid_login_types = df.filter(
            ~col("login_type").isin(valid_login_types)
        ).count()
        business_metrics["invalid_login_types"] = invalid_login_types
        
        # Valid user types
        valid_user_types = ["STANDARD", "GUEST", "CSP_LITE_PORTAL", "ADMIN"]
        invalid_user_types = df.filter(
            ~col("user_type").isin(valid_user_types)
        ).count()
        business_metrics["invalid_user_types"] = invalid_user_types
        
        # Valid log record types
        valid_log_types = ["L", "dffpg", "R"]
        invalid_log_types = df.filter(
            ~col("log_record_type").isin(valid_log_types)
        ).count()
        business_metrics["invalid_log_record_types"] = invalid_log_types
        
        # Timestamp range validation (not older than 1 year)
        old_timestamps = df.filter(
            col("timestamp") < (datetime.utcnow() - timedelta(days=365))
        ).count()
        business_metrics["very_old_timestamps"] = old_timestamps
        
        return business_metrics
    
    def _validate_consistency(self, df: DataFrame) -> Dict[str, int]:
        """Validate data consistency across fields."""
        consistency_metrics = {}
        
        # Check for duplicate events (same user, timestamp, IP)
        duplicate_events = df.groupBy("user_id", "timestamp", "remote_addr").count().filter(
            col("count") > 1
        ).count()
        consistency_metrics["duplicate_events"] = duplicate_events
        
        # Check for impossible login frequencies (>100 logins per minute per user)
        high_frequency_users = df.groupBy("user_id", "timestamp").count().filter(
            col("count") > 100
        ).count()
        consistency_metrics["high_frequency_anomalies"] = high_frequency_users
        
        # Check for inconsistent user types per user
        inconsistent_user_types = df.groupBy("user_id").agg(
            count("user_type").alias("type_count")
        ).filter(col("type_count") > 1).count()
        consistency_metrics["inconsistent_user_types"] = inconsistent_user_types
        
        return consistency_metrics
    
    def _detect_outliers(self, df: DataFrame) -> Dict[str, int]:
        """Detect statistical outliers in numerical fields."""
        outlier_metrics = {}
        
        # User agent length outliers
        ua_stats = df.select(
            mean(length(col("user_agent"))).alias("mean_length"),
            stddev(length(col("user_agent"))).alias("stddev_length")
        ).collect()[0]
        
        if ua_stats["stddev_length"] is not None:
            ua_outliers = df.filter(
                (length(col("user_agent")) > ua_stats["mean_length"] + 3 * ua_stats["stddev_length"]) |
                (length(col("user_agent")) < ua_stats["mean_length"] - 3 * ua_stats["stddev_length"])
            ).count()
            outlier_metrics["user_agent_length_outliers"] = ua_outliers
        
        # Login frequency outliers per organization
        org_login_counts = df.groupBy("organization_id").count()
        login_stats = org_login_counts.select(
            mean(col("count")).alias("mean_logins"),
            stddev(col("count")).alias("stddev_logins")
        ).collect()[0]
        
        if login_stats["stddev_logins"] is not None:
            login_outliers = org_login_counts.filter(
                col("count") > login_stats["mean_logins"] + 3 * login_stats["stddev_logins"]
            ).count()
            outlier_metrics["high_volume_orgs"] = login_outliers
        
        return outlier_metrics
    
    def _count_valid_records(self, df: DataFrame) -> int:
        """Count records that pass all validation rules."""
        valid_df = df.filter(
            # Basic completeness
            col("timestamp").isNotNull() &
            col("organization_id").isNotNull() &
            col("user_id").isNotNull() &
            col("user_agent").isNotNull() &
            col("remote_addr").isNotNull() &
            
            # Format validation
            col("remote_addr").rlike(r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$") &
            col("organization_id").rlike(r"^00D[a-zA-Z0-9]{12,15}$") &
            col("user_id").rlike(r"^005[a-zA-Z0-9]{12,15}$") &
            (length(col("user_agent")) >= 10) &
            (length(col("user_agent")) <= 2000) &
            
            # Business rules
            col("login_type").isin(["i", "A", "R", "r", "k", "o"]) &
            col("user_type").isin(["STANDARD", "GUEST", "CSP_LITE_PORTAL", "ADMIN"]) &
            col("log_record_type").isin(["L", "dffpg", "R"]) &
            
            # Timestamp validation
            (col("timestamp") <= datetime.utcnow()) &
            (col("timestamp") >= (datetime.utcnow() - timedelta(days=365)))
        )
        
        return valid_df.count()
    
    def _calculate_completeness_score(self, completeness_metrics: Dict[str, int]) -> float:
        """Calculate overall completeness score."""
        if not completeness_metrics:
            return 1.0
        
        total_missing = sum(completeness_metrics.values())
        total_fields = len(completeness_metrics)
        
        if total_fields == 0:
            return 1.0
        
        # Assume each field should have 0 missing values for perfect score
        return max(0.0, 1.0 - (total_missing / (total_fields * 1000)))  # Normalize by expected record count
    
    def _calculate_validity_score(self, format_metrics: Dict[str, int], 
                                business_metrics: Dict[str, int]) -> float:
        """Calculate overall validity score."""
        total_invalid = sum(format_metrics.values()) + sum(business_metrics.values())
        
        if total_invalid == 0:
            return 1.0
        
        # Normalize by total expected validations
        return max(0.0, 1.0 - (total_invalid / 10000))  # Normalize by expected record count
    
    def _calculate_consistency_score(self, consistency_metrics: Dict[str, int]) -> float:
        """Calculate overall consistency score."""
        total_inconsistent = sum(consistency_metrics.values())
        
        if total_inconsistent == 0:
            return 1.0
        
        return max(0.0, 1.0 - (total_inconsistent / 1000))  # Normalize by expected record count
    
    def _generate_quality_issues(self, schema_issues: List[str], 
                               completeness_metrics: Dict[str, int],
                               format_metrics: Dict[str, int],
                               business_metrics: Dict[str, int],
                               consistency_metrics: Dict[str, int],
                               outlier_metrics: Dict[str, int]) -> List[str]:
        """Generate list of quality issues found."""
        issues = []
        
        # Schema issues
        issues.extend(schema_issues)
        
        # High missing value rates
        for field, missing_count in completeness_metrics.items():
            if missing_count > 100:  # Threshold for concern
                issues.append(f"High missing value rate in {field}: {missing_count} records")
        
        # Format issues
        for issue_type, count in format_metrics.items():
            if count > 0:
                issues.append(f"{issue_type}: {count} records")
        
        # Business rule violations
        for issue_type, count in business_metrics.items():
            if count > 0:
                issues.append(f"{issue_type}: {count} records")
        
        # Consistency issues
        for issue_type, count in consistency_metrics.items():
            if count > 0:
                issues.append(f"{issue_type}: {count} records")
        
        # Outlier issues
        for issue_type, count in outlier_metrics.items():
            if count > 10:  # Threshold for concern
                issues.append(f"{issue_type}: {count} records")
        
        return issues
    
    def _generate_recommendations(self, quality_issues: List[str]) -> List[str]:
        """Generate recommendations based on quality issues."""
        recommendations = []
        
        if not quality_issues:
            recommendations.append("Data quality is excellent. No issues detected.")
            return recommendations
        
        # Schema recommendations
        if any("Missing required field" in issue for issue in quality_issues):
            recommendations.append("Add missing required fields to data source")
        
        if any("incorrect type" in issue for issue in quality_issues):
            recommendations.append("Fix data type mismatches in source system")
        
        # Completeness recommendations
        if any("missing value rate" in issue for issue in quality_issues):
            recommendations.append("Investigate data collection process for missing values")
            recommendations.append("Consider imputation strategies for missing data")
        
        # Format recommendations
        if any("invalid_ip_addresses" in issue for issue in quality_issues):
            recommendations.append("Validate IP address format at data ingestion")
        
        if any("invalid_organization_ids" in issue or "invalid_user_ids" in issue for issue in quality_issues):
            recommendations.append("Implement Salesforce ID format validation")
        
        # Business rule recommendations
        if any("invalid_login_types" in issue for issue in quality_issues):
            recommendations.append("Update login type validation rules")
        
        # Consistency recommendations
        if any("duplicate_events" in issue for issue in quality_issues):
            recommendations.append("Implement deduplication logic in data pipeline")
        
        if any("high_frequency_anomalies" in issue for issue in quality_issues):
            recommendations.append("Review high-frequency login patterns for data quality issues")
        
        # General recommendations
        recommendations.append("Implement automated data quality monitoring")
        recommendations.append("Set up alerts for data quality degradation")
        
        return recommendations


def validate_pydantic_model(data: dict) -> Tuple[bool, Optional[str]]:
    """
    Validate a single record using Pydantic model.
    
    Args:
        data: Dictionary containing login event data
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        RawLoginEvent(**data)
        return True, None
    except Exception as e:
        return False, str(e)
