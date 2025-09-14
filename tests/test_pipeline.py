"""
Tests for the main login anomaly detection pipeline.
"""

import pytest
import tempfile
import json
from pathlib import Path
from datetime import datetime, timedelta
from pyspark.sql import SparkSession

from ..main.login_anomaly_pipeline import LoginAnomalyPipeline, create_default_configuration
from ..models.data_models import ModelConfiguration


@pytest.fixture(scope="module")
def spark():
    """Create Spark session for testing."""
    spark = SparkSession.builder \
        .appName("TestPipeline") \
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
        spark_app_name="TestPipeline",
        spark_master="local[2]"
    )


@pytest.fixture
def sample_training_data():
    """Create sample training data."""
    base_time = datetime.now() - timedelta(hours=2)
    events = []
    
    # Create training events for multiple orgs/users
    for org_id in range(3):
        for user_id in range(10):
            for i in range(20):  # 20 events per user
                event = {
                    "timestamp": (base_time + timedelta(minutes=i)).isoformat(),
                    "organization_id": f"00D00000000{org_id:04d}EAA",
                    "user_id": f"005000000{user_id:06d}AAA",
                    "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "remote_addr": f"192.168.{org_id}.{user_id}",
                    "login_type": "i",
                    "user_type": "STANDARD",
                    "result_code": "0" if i % 10 != 0 else "20010",  # 10% failure rate
                    "log_record_type": "L",
                    "sid_hash": f"sid_hash_{org_id}_{user_id}_{i}",
                    "login_url": "login.salesforce.com",
                    "uri": "/login",
                    "browser_id": f"browser_{org_id}_{user_id}",
                    "login_sub_type": None
                }
                events.append(event)
    
    return events


@pytest.fixture
def sample_test_data():
    """Create sample test data with some anomalies."""
    base_time = datetime.now() - timedelta(minutes=30)
    events = []
    
    # Normal events
    for i in range(50):
        event = {
            "timestamp": (base_time + timedelta(minutes=i)).isoformat(),
            "organization_id": "00D000000000001EAA",
            "user_id": f"005000000{i:06d}AAA",
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "remote_addr": f"192.168.1.{i % 255}",
            "login_type": "i",
            "user_type": "STANDARD",
            "result_code": "0",
            "log_record_type": "L",
            "sid_hash": f"sid_hash_{i}",
            "login_url": "login.salesforce.com",
            "uri": "/login",
            "browser_id": f"browser_{i}",
            "login_sub_type": None
        }
        events.append(event)
    
    # Add some anomalous events
    for i in range(10):
        anomaly_event = {
            "timestamp": (base_time + timedelta(minutes=i * 2)).isoformat(),
            "organization_id": "00D000000000001EAA",
            "user_id": "005000000000999AAA",  # Same user for all anomalies
            "user_agent": "python-requests/2.25.1",  # Suspicious user agent
            "remote_addr": "192.168.1.100",  # Same IP
            "login_type": "i",
            "user_type": "STANDARD",
            "result_code": "20010",  # Failed login
            "log_record_type": "L",
            "sid_hash": f"anomaly_sid_{i}",
            "login_url": "login.salesforce.com",
            "uri": "/login",
            "browser_id": f"anomaly_browser_{i}",
            "login_sub_type": None
        }
        events.append(anomaly_event)
    
    return events


@pytest.fixture
def temp_files(sample_training_data, sample_test_data):
    """Create temporary files for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Create training data file
        training_file = temp_path / "training_data.jsonl"
        with open(training_file, 'w') as f:
            for event in sample_training_data:
                json.dump(event, f)
                f.write('\n')
        
        # Create test data file
        test_file = temp_path / "test_data.jsonl"
        with open(test_file, 'w') as f:
            for event in sample_test_data:
                json.dump(event, f)
                f.write('\n')
        
        # Create block list file
        blocklist_file = temp_path / "blocklist.json"
        blocklist_data = {
            "block_list_entries": [
                {
                    "entry_type": "ip_address",
                    "value": "192.168.1.100",
                    "reason": "Test blocked IP",
                    "severity": "HIGH",
                    "created_date": datetime.now().isoformat(),
                    "is_active": True
                }
            ]
        }
        with open(blocklist_file, 'w') as f:
            json.dump(blocklist_data, f)
        
        # Create output directory
        output_dir = temp_path / "output"
        output_dir.mkdir()
        
        yield {
            'training_file': str(training_file),
            'test_file': str(test_file),
            'blocklist_file': str(blocklist_file),
            'output_dir': str(output_dir),
            'temp_dir': str(temp_path)
        }


class TestLoginAnomalyPipeline:
    """Test cases for Login Anomaly Pipeline."""
    
    def test_initialization(self, config):
        """Test pipeline initialization."""
        pipeline = LoginAnomalyPipeline(config)
        
        assert pipeline.config == config
        assert pipeline.spark is not None
        assert not pipeline.is_trained
        assert pipeline.last_training_time is None
        assert pipeline.processing_stats['total_events_processed'] == 0
        
        # Clean up
        pipeline.cleanup()
    
    def test_train_models(self, config, temp_files):
        """Test model training."""
        # Update config with test block list path
        config.block_list_path = temp_files['blocklist_file']
        
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Train models
            training_results = pipeline.train_models(temp_files['training_file'])
            
            # Verify training completed
            assert training_results['training_completed']
            assert pipeline.is_trained
            assert pipeline.last_training_time is not None
            assert training_results['training_data_records'] > 0
            assert 'feature_importance' in training_results
            
        finally:
            pipeline.cleanup()
    
    def test_process_login_events(self, config, temp_files):
        """Test event processing."""
        config.block_list_path = temp_files['blocklist_file']
        output_file = Path(temp_files['output_dir']) / "results.parquet"
        
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Train first
            pipeline.train_models(temp_files['training_file'])
            
            # Process events
            processing_results = pipeline.process_login_events(
                temp_files['test_file'], 
                str(output_file)
            )
            
            # Verify processing completed
            assert processing_results['processing_completed']
            assert processing_results['input_records'] > 0
            assert processing_results['valid_records'] > 0
            assert 'statistics' in processing_results
            
            # Check that output file was created
            assert output_file.exists()
            
            # Verify some anomalies were detected (we added suspicious events)
            stats = processing_results['statistics']
            assert stats['total_records'] > 0
            
        finally:
            pipeline.cleanup()
    
    def test_untrained_processing_fails(self, config, temp_files):
        """Test that processing fails without training."""
        config.block_list_path = temp_files['blocklist_file']
        
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Try to process without training
            with pytest.raises(ValueError, match="Models must be trained"):
                pipeline.process_login_events(temp_files['test_file'])
                
        finally:
            pipeline.cleanup()
    
    def test_insufficient_training_data(self, config, temp_files):
        """Test handling of insufficient training data."""
        config.block_list_path = temp_files['blocklist_file']
        config.min_events_for_profiling = 1000  # Set very high threshold
        
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Should fail due to insufficient data
            with pytest.raises(ValueError, match="Insufficient training data"):
                pipeline.train_models(temp_files['training_file'])
                
        finally:
            pipeline.cleanup()
    
    def test_save_and_load_models(self, config, temp_files):
        """Test model saving and loading."""
        config.block_list_path = temp_files['blocklist_file']
        model_path = Path(temp_files['temp_dir']) / "saved_model"
        
        # Train and save
        pipeline1 = LoginAnomalyPipeline(config)
        
        try:
            pipeline1.train_models(temp_files['training_file'])
            pipeline1.save_models(str(model_path))
            
            # Verify model files were created
            assert (model_path / "pca_model").exists()
            assert (model_path / "configuration.json").exists()
            assert (model_path / "pipeline_metadata.json").exists()
            
        finally:
            pipeline1.cleanup()
        
        # Load in new pipeline
        pipeline2 = LoginAnomalyPipeline(config)
        
        try:
            pipeline2.load_models(str(model_path))
            
            # Verify loading worked
            assert pipeline2.is_trained
            assert pipeline2.last_training_time is not None
            
            # Should be able to process events
            results = pipeline2.process_login_events(temp_files['test_file'])
            assert results['processing_completed']
            
        finally:
            pipeline2.cleanup()
    
    def test_pipeline_status(self, config, temp_files):
        """Test pipeline status reporting."""
        config.block_list_path = temp_files['blocklist_file']
        
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Initial status
            status = pipeline.get_pipeline_status()
            assert not status['pipeline_status']['is_trained']
            assert status['pipeline_status']['last_training_time'] is None
            
            # Train and check status
            pipeline.train_models(temp_files['training_file'])
            status = pipeline.get_pipeline_status()
            assert status['pipeline_status']['is_trained']
            assert status['pipeline_status']['last_training_time'] is not None
            
            # Process events and check cumulative stats
            pipeline.process_login_events(temp_files['test_file'])
            status = pipeline.get_pipeline_status()
            assert status['cumulative_statistics']['total_events_processed'] > 0
            assert status['cumulative_statistics']['pipeline_runs'] == 1
            
        finally:
            pipeline.cleanup()
    
    def test_retrain_models(self, config, temp_files):
        """Test model retraining."""
        config.block_list_path = temp_files['blocklist_file']
        
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Initial training
            pipeline.train_models(temp_files['training_file'])
            initial_training_time = pipeline.last_training_time
            
            # Retrain with same data
            retrain_results = pipeline.retrain_models(temp_files['training_file'])
            
            # Verify retraining completed
            assert retrain_results['retraining_completed']
            assert pipeline.last_training_time > initial_training_time
            assert retrain_results['new_training_records'] > 0
            
        finally:
            pipeline.cleanup()
    
    def test_load_nonexistent_models(self, config):
        """Test loading models from nonexistent path."""
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            with pytest.raises(FileNotFoundError):
                pipeline.load_models("/nonexistent/path")
                
        finally:
            pipeline.cleanup()
    
    def test_save_untrained_models(self, config, temp_files):
        """Test saving untrained models fails."""
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            with pytest.raises(ValueError, match="No trained models to save"):
                pipeline.save_models(temp_files['temp_dir'])
                
        finally:
            pipeline.cleanup()


class TestPipelineUtilities:
    """Test utility functions for pipeline management."""
    
    def test_create_default_configuration(self):
        """Test default configuration creation."""
        config = create_default_configuration()
        
        assert isinstance(config, ModelConfiguration)
        assert config.pca_components > 0
        assert 0.0 < config.anomaly_threshold < 1.0
        assert 0.0 < config.credential_stuffing_threshold < 1.0
        assert config.min_events_for_profiling > 0
        assert config.spark_app_name is not None
    
    def test_data_loading_json(self, config, temp_files):
        """Test loading JSON data."""
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            df = pipeline._load_data(temp_files['training_file'])
            assert df.count() > 0
            assert 'timestamp' in df.columns
            assert 'organization_id' in df.columns
            
        finally:
            pipeline.cleanup()
    
    def test_data_loading_nonexistent_file(self, config):
        """Test loading nonexistent file."""
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            with pytest.raises(FileNotFoundError):
                pipeline._load_data("/nonexistent/file.json")
                
        finally:
            pipeline.cleanup()
    
    def test_filter_valid_records(self, config, temp_files):
        """Test valid record filtering."""
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Load data and filter
            df = pipeline._load_data(temp_files['training_file'])
            valid_df = pipeline._filter_valid_records(df)
            
            # Should have some valid records
            assert valid_df.count() > 0
            assert valid_df.count() <= df.count()  # Can't have more valid than total
            
        finally:
            pipeline.cleanup()
    
    def test_processing_statistics_calculation(self, config, temp_files):
        """Test processing statistics calculation."""
        config.block_list_path = temp_files['blocklist_file']
        
        pipeline = LoginAnomalyPipeline(config)
        
        try:
            # Train and process
            pipeline.train_models(temp_files['training_file'])
            results = pipeline.process_login_events(temp_files['test_file'])
            
            # Check statistics structure
            stats = results['statistics']
            required_keys = [
                'total_records', 'anomalies_detected', 'credential_stuffing_detected',
                'blocked_events', 'overall_anomalies', 'anomaly_rate'
            ]
            
            for key in required_keys:
                assert key in stats
                assert isinstance(stats[key], (int, float))
                assert stats[key] >= 0
            
            # Rates should be between 0 and 1
            assert 0.0 <= stats['anomaly_rate'] <= 1.0
            assert 0.0 <= stats['credential_stuffing_rate'] <= 1.0
            assert 0.0 <= stats['block_rate'] <= 1.0
            
        finally:
            pipeline.cleanup()
