"""
Tests for PCA-based anomaly detection module.
"""

import pytest
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, TimestampType

from ..models.data_models import ModelConfiguration
from ..detection.pca_anomaly_detector import PCALoginAnomalyDetector


@pytest.fixture(scope="module")
def spark():
    """Create Spark session for testing."""
    spark = SparkSession.builder \
        .appName("TestPCADetector") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    yield spark
    spark.stop()


@pytest.fixture
def config():
    """Create test configuration."""
    return ModelConfiguration(
        pca_components=5,
        variance_threshold=0.9,
        anomaly_threshold=0.8,
        credential_stuffing_threshold=0.7,
        min_events_for_profiling=5,
        time_window_hours=24,
        enable_geo_features=True,
        enable_temporal_features=True,
        block_list_path="test_blocklist.json",
        spark_app_name="TestApp",
        spark_master="local[2]"
    )


@pytest.fixture
def sample_data(spark):
    """Create sample login data for testing."""
    schema = StructType([
        StructField("timestamp", TimestampType(), False),
        StructField("organization_id", StringType(), False),
        StructField("user_id", StringType(), False),
        StructField("user_agent", StringType(), False),
        StructField("remote_addr", StringType(), False),
        StructField("login_type", StringType(), False),
        StructField("user_type", StringType(), False),
        StructField("result_code", StringType(), False),
        StructField("log_record_type", StringType(), False)
    ])
    
    # Create sample data
    base_time = datetime.now() - timedelta(hours=1)
    data = []
    
    for i in range(100):
        data.append((
            base_time + timedelta(minutes=i),
            f"00D000000000{i:03d}EAA",
            f"005000000000{i:03d}AAA",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            f"192.168.1.{i % 255}",
            "i",
            "STANDARD",
            "0" if i % 10 != 0 else "20010",  # 10% failure rate
            "L"
        ))
    
    return spark.createDataFrame(data, schema)


class TestPCALoginAnomalyDetector:
    """Test cases for PCA Login Anomaly Detector."""
    
    def test_initialization(self, config, spark):
        """Test detector initialization."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        assert detector.config == config
        assert detector.spark == spark
        assert not detector.is_trained
        assert detector.feature_pipeline is None
        assert detector.pca_model is None
        assert detector.scaler_model is None
    
    def test_feature_extraction(self, config, spark, sample_data):
        """Test feature extraction from login events."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Extract features
        feature_df = detector.extract_features(sample_data)
        
        # Check that features were added
        expected_features = [
            "ip_entropy", "user_agent_entropy", "login_frequency",
            "failure_rate", "unique_ips_count", "time_variance",
            "geo_anomaly_score", "rapid_succession_logins", "multiple_user_agents"
        ]
        
        for feature in expected_features:
            assert feature in feature_df.columns
        
        # Check that we have data
        assert feature_df.count() > 0
    
    def test_categorical_encoding(self, config, spark, sample_data):
        """Test categorical feature encoding."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Extract and encode features
        feature_df = detector.extract_features(sample_data)
        
        # Check encoded categorical features
        assert "login_type_encoded" in feature_df.columns
        assert "user_type_encoded" in feature_df.columns
        
        # Verify encoding worked
        encoded_values = feature_df.select("login_type_encoded").distinct().collect()
        assert len(encoded_values) > 0
    
    def test_model_training(self, config, spark, sample_data):
        """Test PCA model training."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Extract features
        feature_df = detector.extract_features(sample_data)
        
        # Train model
        detector.train_model(feature_df)
        
        # Verify training completed
        assert detector.is_trained
        assert detector.feature_pipeline is not None
        assert detector.pca_model is not None
        assert detector.scaler_model is not None
    
    def test_anomaly_detection(self, config, spark, sample_data):
        """Test anomaly detection on trained model."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Extract features and train
        feature_df = detector.extract_features(sample_data)
        detector.train_model(feature_df)
        
        # Detect anomalies
        result_df = detector.detect_anomalies(feature_df)
        
        # Check result columns
        expected_columns = [
            "pca_anomaly_score", "reconstruction_error", 
            "is_anomaly", "confidence_score"
        ]
        
        for col in expected_columns:
            assert col in result_df.columns
        
        # Verify we have results
        assert result_df.count() > 0
        
        # Check score ranges
        scores = result_df.select("pca_anomaly_score").collect()
        for row in scores:
            score = row["pca_anomaly_score"]
            assert 0.0 <= score <= 1.0
    
    def test_feature_importance(self, config, spark, sample_data):
        """Test feature importance calculation."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Extract features and train
        feature_df = detector.extract_features(sample_data)
        detector.train_model(feature_df)
        
        # Get feature importance
        importance = detector.get_feature_importance()
        
        # Verify importance structure
        assert isinstance(importance, dict)
        assert len(importance) > 0
        
        # Check that importance values sum to approximately 1.0
        total_importance = sum(importance.values())
        assert abs(total_importance - 1.0) < 0.1
        
        # Check that all values are non-negative
        for value in importance.values():
            assert value >= 0.0
    
    def test_anomaly_explanation(self, config, spark, sample_data):
        """Test anomaly explanation functionality."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Extract features and train
        feature_df = detector.extract_features(sample_data)
        detector.train_model(feature_df)
        
        # Create sample anomaly record
        anomaly_record = {
            "ip_entropy": 0.9,
            "user_agent_entropy": 0.8,
            "login_frequency": 50,
            "failure_rate": 0.8,
            "unique_ips_count": 10,
            "rapid_succession_logins": 15,
            "multiple_user_agents": 5
        }
        
        # Get explanation
        explanations = detector.explain_anomaly(anomaly_record)
        
        # Verify explanations
        assert isinstance(explanations, list)
        assert len(explanations) > 0
        
        # Check for specific explanations based on high values
        explanation_text = " ".join(explanations)
        assert "High login failure rate" in explanation_text or "failure_rate" in explanation_text
    
    def test_insufficient_training_data(self, config, spark):
        """Test handling of insufficient training data."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Create minimal dataset (less than min_events_for_profiling)
        schema = StructType([
            StructField("timestamp", TimestampType(), False),
            StructField("organization_id", StringType(), False),
            StructField("user_id", StringType(), False),
            StructField("user_agent", StringType(), False),
            StructField("remote_addr", StringType(), False),
            StructField("login_type", StringType(), False),
            StructField("user_type", StringType(), False),
            StructField("result_code", StringType(), False),
            StructField("log_record_type", StringType(), False)
        ])
        
        minimal_data = spark.createDataFrame([(
            datetime.now(),
            "00D000000000001EAA",
            "005000000000001AAA", 
            "Mozilla/5.0",
            "192.168.1.1",
            "i",
            "STANDARD",
            "0",
            "L"
        )], schema)
        
        feature_df = detector.extract_features(minimal_data)
        
        # Should raise error due to insufficient data
        with pytest.raises(ValueError, match="No organizations have sufficient data"):
            detector.train_model(feature_df)
    
    def test_untrained_model_detection(self, config, spark, sample_data):
        """Test that detection fails on untrained model."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        feature_df = detector.extract_features(sample_data)
        
        # Should raise error when trying to detect without training
        with pytest.raises(ValueError, match="Model must be trained"):
            detector.detect_anomalies(feature_df)
    
    def test_untrained_model_feature_importance(self, config, spark):
        """Test that feature importance fails on untrained model."""
        detector = PCALoginAnomalyDetector(config, spark)
        
        # Should raise error when trying to get importance without training
        with pytest.raises(ValueError, match="Model must be trained"):
            detector.get_feature_importance()


class TestPCAUtilityFunctions:
    """Test utility functions for PCA analysis."""
    
    def test_analyze_pca_components(self, config, spark, sample_data):
        """Test PCA component analysis function."""
        from ..detection.pca_anomaly_detector import analyze_pca_components
        
        detector = PCALoginAnomalyDetector(config, spark)
        feature_df = detector.extract_features(sample_data)
        detector.train_model(feature_df)
        
        # Analyze components
        analysis = analyze_pca_components(detector.pca_model, detector.all_features)
        
        # Verify analysis structure
        assert isinstance(analysis, dict)
        assert len(analysis) == config.pca_components
        
        # Check component names
        for i in range(config.pca_components):
            component_name = f"PC{i+1}"
            assert component_name in analysis
            
            # Check feature contributions
            contributions = analysis[component_name]
            assert isinstance(contributions, dict)
            assert len(contributions) == len(detector.all_features)
    
    def test_calculate_anomaly_threshold(self):
        """Test anomaly threshold calculation."""
        from ..detection.pca_anomaly_detector import calculate_anomaly_threshold
        
        # Test with sample scores
        scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        
        # Test different percentiles
        threshold_95 = calculate_anomaly_threshold(scores, 95.0)
        threshold_90 = calculate_anomaly_threshold(scores, 90.0)
        
        # Verify thresholds
        assert 0.0 <= threshold_95 <= 1.0
        assert 0.0 <= threshold_90 <= 1.0
        assert threshold_95 >= threshold_90  # Higher percentile should give higher threshold
        
        # Test edge cases
        single_score = [0.5]
        threshold_single = calculate_anomaly_threshold(single_score, 95.0)
        assert threshold_single == 0.5
