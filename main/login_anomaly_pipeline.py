"""
Main orchestration module for the simplified login anomaly detection pipeline.
Coordinates all components for scalable, end-to-end anomaly detection.
"""

import logging
import sys
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import json

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, lit, current_timestamp
from pyspark.sql.types import StructType

from ..models.data_models import (
    ModelConfiguration, DataQualityReport, AnomalyDetectionResult
)
from ..validation.data_quality import DataQualityValidator
from ..detection.pca_anomaly_detector import PCALoginAnomalyDetector
from ..detection.credential_stuffing_detector import CredentialStuffingDetector
from ..security.blocklist_manager import BlockListManager


class LoginAnomalyPipeline:
    """
    Main pipeline orchestrator for login anomaly detection.
    
    This class coordinates all components of the anomaly detection system,
    providing a unified interface for processing login events and detecting
    anomalous behavior patterns.
    """
    
    def __init__(self, config: ModelConfiguration):
        """
        Initialize the login anomaly detection pipeline.
        
        Args:
            config: Model configuration parameters
        """
        self.config = config
        self.logger = self._setup_logging()
        
        # Initialize Spark session
        self.spark = self._initialize_spark()
        
        # Initialize pipeline components
        self.data_validator = DataQualityValidator(self.spark)
        self.pca_detector = PCALoginAnomalyDetector(self.config, self.spark)
        self.credential_stuffing_detector = CredentialStuffingDetector(self.config, self.spark)
        self.blocklist_manager = BlockListManager(self.spark, self.config.block_list_path)
        
        # Pipeline state
        self.is_trained = False
        self.last_training_time = None
        self.processing_stats = {
            'total_events_processed': 0,
            'anomalies_detected': 0,
            'credential_stuffing_detected': 0,
            'blocked_events': 0,
            'pipeline_runs': 0
        }
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler('login_anomaly_pipeline.log')
            ]
        )
        return logging.getLogger(__name__)
    
    def _initialize_spark(self) -> SparkSession:
        """Initialize Spark session with optimized configuration."""
        self.logger.info("Initializing Spark session")
        
        spark = SparkSession.builder \
            .appName(self.config.spark_app_name) \
            .master(self.config.spark_master) \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
            .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
            .getOrCreate()
        
        spark.sparkContext.setLogLevel("WARN")
        
        self.logger.info(f"Spark session initialized: {spark.version}")
        return spark
    
    def train_models(self, training_data_path: str) -> Dict:
        """
        Train the anomaly detection models using historical data.
        
        Args:
            training_data_path: Path to training data
            
        Returns:
            Dictionary containing training results and metrics
        """
        self.logger.info(f"Starting model training with data from: {training_data_path}")
        
        try:
            # Load and validate training data
            training_df = self._load_data(training_data_path)
            
            # Perform data quality validation
            quality_report = self.data_validator.validate_dataframe(training_df)
            self.logger.info(f"Data quality validation completed. Score: {quality_report.validity_score:.3f}")
            
            if quality_report.validity_score < 0.7:
                self.logger.warning("Low data quality detected. Consider data cleaning.")
            
            # Filter to valid records only
            valid_training_df = self._filter_valid_records(training_df)
            
            if valid_training_df.count() < self.config.min_events_for_profiling:
                raise ValueError(f"Insufficient training data: {valid_training_df.count()} records")
            
            # Extract features for PCA training
            feature_df = self.pca_detector.extract_features(valid_training_df)
            
            # Train PCA anomaly detection model
            self.pca_detector.train_model(feature_df)
            
            # Update training state
            self.is_trained = True
            self.last_training_time = datetime.utcnow()
            
            # Generate training report
            training_report = {
                'training_completed': True,
                'training_timestamp': self.last_training_time.isoformat(),
                'training_data_records': valid_training_df.count(),
                'data_quality_score': quality_report.validity_score,
                'pca_components': self.config.pca_components,
                'feature_importance': self.pca_detector.get_feature_importance(),
                'quality_issues': quality_report.quality_issues[:5],  # Top 5 issues
                'recommendations': quality_report.recommendations[:3]  # Top 3 recommendations
            }
            
            self.logger.info("Model training completed successfully")
            return training_report
            
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            raise
    
    def process_login_events(self, input_data_path: str, 
                           output_path: Optional[str] = None) -> Dict:
        """
        Process login events through the complete anomaly detection pipeline.
        
        Args:
            input_data_path: Path to input login event data
            output_path: Optional path to save results
            
        Returns:
            Dictionary containing processing results and statistics
        """
        self.logger.info(f"Processing login events from: {input_data_path}")
        
        if not self.is_trained:
            raise ValueError("Models must be trained before processing events")
        
        try:
            # Load input data
            input_df = self._load_data(input_data_path)
            
            # Data quality validation
            quality_report = self.data_validator.validate_dataframe(input_df)
            
            # Filter to valid records
            valid_df = self._filter_valid_records(input_df)
            
            # Apply block list filtering
            blocked_df = self.blocklist_manager.apply_block_list_to_dataframe(valid_df)
            
            # Extract features for anomaly detection
            feature_df = self.pca_detector.extract_features(blocked_df)
            
            # Perform PCA-based anomaly detection
            pca_results_df = self.pca_detector.detect_anomalies(feature_df)
            
            # Perform credential stuffing detection
            credential_stuffing_df = self.credential_stuffing_detector.detect_credential_stuffing_patterns(
                pca_results_df
            )
            
            # Combine all detection results
            final_results_df = self._combine_detection_results(credential_stuffing_df)
            
            # Generate processing statistics
            processing_stats = self._calculate_processing_statistics(final_results_df)
            
            # Save results if output path provided
            if output_path:
                self._save_results(final_results_df, output_path)
            
            # Update pipeline statistics
            self._update_pipeline_statistics(processing_stats)
            
            # Generate comprehensive report
            processing_report = {
                'processing_completed': True,
                'processing_timestamp': datetime.utcnow().isoformat(),
                'input_records': input_df.count(),
                'valid_records': valid_df.count(),
                'data_quality_score': quality_report.validity_score,
                'statistics': processing_stats,
                'blocklist_stats': self.blocklist_manager.get_block_list_statistics().__dict__,
                'output_path': output_path
            }
            
            self.logger.info(f"Processing completed. Detected {processing_stats['anomalies_detected']} anomalies")
            return processing_report
            
        except Exception as e:
            self.logger.error(f"Event processing failed: {e}")
            raise
    
    def _load_data(self, data_path: str) -> DataFrame:
        """Load data from various sources (JSON, Parquet, CSV)."""
        self.logger.debug(f"Loading data from: {data_path}")
        
        path = Path(data_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        # Determine file format and load accordingly
        if path.suffix.lower() == '.json':
            df = self.spark.read.json(data_path)
        elif path.suffix.lower() == '.parquet':
            df = self.spark.read.parquet(data_path)
        elif path.suffix.lower() == '.csv':
            df = self.spark.read.option("header", "true").csv(data_path)
        else:
            # Try to infer format
            try:
                df = self.spark.read.json(data_path)
            except:
                try:
                    df = self.spark.read.parquet(data_path)
                except:
                    df = self.spark.read.option("header", "true").csv(data_path)
        
        self.logger.debug(f"Loaded {df.count()} records from {data_path}")
        return df
    
    def _filter_valid_records(self, df: DataFrame) -> DataFrame:
        """Filter DataFrame to include only valid records."""
        valid_df = df.filter(
            # Basic completeness checks
            col("timestamp").isNotNull() &
            col("organization_id").isNotNull() &
            col("user_id").isNotNull() &
            col("user_agent").isNotNull() &
            col("remote_addr").isNotNull() &
            col("login_type").isNotNull() &
            col("result_code").isNotNull() &
            
            # Format validations
            col("organization_id").rlike(r"^00D[a-zA-Z0-9]{12,15}$") &
            col("user_id").rlike(r"^005[a-zA-Z0-9]{12,15}$") &
            col("remote_addr").rlike(r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$") &
            
            # Business rule validations
            col("login_type").isin(["i", "A", "R", "r", "k", "o"]) &
            
            # Timestamp validation (not in future, not too old)
            (col("timestamp") <= current_timestamp()) &
            (col("timestamp") >= (current_timestamp() - lit(365 * 24 * 3600)))  # 1 year
        )
        
        return valid_df
    
    def _combine_detection_results(self, df: DataFrame) -> DataFrame:
        """Combine results from all detection methods."""
        combined_df = df.withColumn(
            # Overall anomaly flag
            "is_anomaly_overall",
            col("is_anomaly") | col("is_credential_stuffing") | col("is_blocked")
        ).withColumn(
            # Combined risk score
            "combined_risk_score",
            (col("pca_anomaly_score") * 0.4 + 
             col("credential_stuffing_score") * 0.4 + 
             when(col("is_blocked"), 1.0).otherwise(0.0) * 0.2)
        ).withColumn(
            # Detection methods used
            "detection_methods",
            when(col("is_anomaly"), "PCA_Anomaly").otherwise("") +
            when(col("is_credential_stuffing"), ",CredentialStuffing").otherwise("") +
            when(col("is_blocked"), ",BlockList").otherwise("")
        ).withColumn(
            # Processing timestamp
            "processing_timestamp",
            current_timestamp()
        )
        
        return combined_df
    
    def _calculate_processing_statistics(self, df: DataFrame) -> Dict:
        """Calculate comprehensive processing statistics."""
        stats = df.select(
            col("*").alias("total_records"),
            col("is_anomaly").alias("pca_anomalies"),
            col("is_credential_stuffing").alias("credential_stuffing"),
            col("is_blocked").alias("blocked"),
            col("is_anomaly_overall").alias("overall_anomalies")
        ).agg(
            count("*").alias("total_records"),
            sum(when(col("pca_anomalies"), 1).otherwise(0)).alias("pca_anomalies"),
            sum(when(col("credential_stuffing"), 1).otherwise(0)).alias("credential_stuffing"),
            sum(when(col("blocked"), 1).otherwise(0)).alias("blocked"),
            sum(when(col("overall_anomalies"), 1).otherwise(0)).alias("overall_anomalies")
        ).collect()[0]
        
        total = stats['total_records']
        
        return {
            'total_records': total,
            'anomalies_detected': stats['pca_anomalies'],
            'credential_stuffing_detected': stats['credential_stuffing'],
            'blocked_events': stats['blocked'],
            'overall_anomalies': stats['overall_anomalies'],
            'anomaly_rate': stats['pca_anomalies'] / total if total > 0 else 0.0,
            'credential_stuffing_rate': stats['credential_stuffing'] / total if total > 0 else 0.0,
            'block_rate': stats['blocked'] / total if total > 0 else 0.0,
            'overall_anomaly_rate': stats['overall_anomalies'] / total if total > 0 else 0.0
        }
    
    def _save_results(self, df: DataFrame, output_path: str) -> None:
        """Save processing results to specified path."""
        self.logger.info(f"Saving results to: {output_path}")
        
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # Save in multiple formats for flexibility
        if output_path_obj.suffix.lower() == '.parquet':
            df.write.mode("overwrite").parquet(output_path)
        elif output_path_obj.suffix.lower() == '.json':
            df.write.mode("overwrite").json(output_path)
        else:
            # Default to parquet for efficiency
            df.write.mode("overwrite").parquet(output_path)
        
        # Also save a summary report
        summary_path = output_path_obj.parent / f"{output_path_obj.stem}_summary.json"
        processing_stats = self._calculate_processing_statistics(df)
        
        with open(summary_path, 'w') as f:
            json.dump({
                'processing_timestamp': datetime.utcnow().isoformat(),
                'output_path': str(output_path),
                'statistics': processing_stats,
                'configuration': {
                    'pca_components': self.config.pca_components,
                    'anomaly_threshold': self.config.anomaly_threshold,
                    'credential_stuffing_threshold': self.config.credential_stuffing_threshold
                }
            }, f, indent=2)
    
    def _update_pipeline_statistics(self, processing_stats: Dict) -> None:
        """Update cumulative pipeline statistics."""
        self.processing_stats['total_events_processed'] += processing_stats['total_records']
        self.processing_stats['anomalies_detected'] += processing_stats['anomalies_detected']
        self.processing_stats['credential_stuffing_detected'] += processing_stats['credential_stuffing_detected']
        self.processing_stats['blocked_events'] += processing_stats['blocked_events']
        self.processing_stats['pipeline_runs'] += 1
    
    def get_pipeline_status(self) -> Dict:
        """Get current pipeline status and statistics."""
        return {
            'pipeline_status': {
                'is_trained': self.is_trained,
                'last_training_time': self.last_training_time.isoformat() if self.last_training_time else None,
                'spark_version': self.spark.version,
                'configuration': {
                    'pca_components': self.config.pca_components,
                    'anomaly_threshold': self.config.anomaly_threshold,
                    'credential_stuffing_threshold': self.config.credential_stuffing_threshold,
                    'min_events_for_profiling': self.config.min_events_for_profiling
                }
            },
            'cumulative_statistics': self.processing_stats,
            'blocklist_statistics': self.blocklist_manager.get_block_list_statistics().__dict__
        }
    
    def retrain_models(self, new_training_data_path: str) -> Dict:
        """
        Retrain models with new data (incremental learning).
        
        Args:
            new_training_data_path: Path to new training data
            
        Returns:
            Dictionary containing retraining results
        """
        self.logger.info("Starting model retraining")
        
        # Load new training data
        new_training_df = self._load_data(new_training_data_path)
        
        # Validate new data
        quality_report = self.data_validator.validate_dataframe(new_training_df)
        
        if quality_report.validity_score < 0.7:
            self.logger.warning("New training data has low quality. Proceeding with caution.")
        
        # Filter to valid records
        valid_new_df = self._filter_valid_records(new_training_df)
        
        # Extract features
        feature_df = self.pca_detector.extract_features(valid_new_df)
        
        # Perform incremental update
        self.pca_detector.update_model_incrementally(feature_df)
        
        # Update training timestamp
        self.last_training_time = datetime.utcnow()
        
        return {
            'retraining_completed': True,
            'retraining_timestamp': self.last_training_time.isoformat(),
            'new_training_records': valid_new_df.count(),
            'data_quality_score': quality_report.validity_score
        }
    
    def save_models(self, model_save_path: str) -> None:
        """Save trained models to disk."""
        if not self.is_trained:
            raise ValueError("No trained models to save")
        
        model_path = Path(model_save_path)
        model_path.mkdir(parents=True, exist_ok=True)
        
        # Save PCA model
        pca_model_path = model_path / "pca_model"
        self.pca_detector.save_model(str(pca_model_path))
        
        # Save configuration
        config_path = model_path / "configuration.json"
        with open(config_path, 'w') as f:
            json.dump(self.config.__dict__, f, indent=2, default=str)
        
        # Save pipeline metadata
        metadata_path = model_path / "pipeline_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({
                'training_timestamp': self.last_training_time.isoformat() if self.last_training_time else None,
                'pipeline_statistics': self.processing_stats,
                'model_version': '1.0'
            }, f, indent=2)
        
        self.logger.info(f"Models saved to: {model_save_path}")
    
    def load_models(self, model_load_path: str) -> None:
        """Load trained models from disk."""
        model_path = Path(model_load_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model path not found: {model_load_path}")
        
        # Load PCA model
        pca_model_path = model_path / "pca_model"
        if pca_model_path.exists():
            self.pca_detector.load_model(str(pca_model_path))
        
        # Load pipeline metadata
        metadata_path = model_path / "pipeline_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                if metadata.get('training_timestamp'):
                    self.last_training_time = datetime.fromisoformat(metadata['training_timestamp'])
                self.processing_stats.update(metadata.get('pipeline_statistics', {}))
        
        self.is_trained = True
        self.logger.info(f"Models loaded from: {model_load_path}")
    
    def cleanup(self) -> None:
        """Clean up resources and stop Spark session."""
        self.logger.info("Cleaning up pipeline resources")
        
        if hasattr(self, 'spark') and self.spark:
            self.spark.stop()
        
        self.logger.info("Pipeline cleanup completed")


# Utility functions for pipeline management
def create_default_configuration() -> ModelConfiguration:
    """Create a default model configuration."""
    return ModelConfiguration(
        pca_components=10,
        variance_threshold=0.95,
        anomaly_threshold=0.8,
        credential_stuffing_threshold=0.7,
        min_events_for_profiling=7,
        time_window_hours=24,
        enable_geo_features=True,
        enable_temporal_features=True,
        block_list_path="config/blocklist.json",
        block_list_refresh_interval=3600,
        spark_app_name="LoginAnomalyDetection",
        spark_master="local[*]"
    )


def run_pipeline_from_config(config_path: str, 
                           training_data_path: str,
                           input_data_path: str,
                           output_path: str) -> Dict:
    """
    Run the complete pipeline from configuration file.
    
    Args:
        config_path: Path to configuration file
        training_data_path: Path to training data
        input_data_path: Path to input data
        output_path: Path for output results
        
    Returns:
        Dictionary containing execution results
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    
    config = ModelConfiguration(**config_dict)
    
    # Initialize and run pipeline
    pipeline = LoginAnomalyPipeline(config)
    
    try:
        # Train models
        training_results = pipeline.train_models(training_data_path)
        
        # Process events
        processing_results = pipeline.process_login_events(input_data_path, output_path)
        
        # Get final status
        final_status = pipeline.get_pipeline_status()
        
        return {
            'execution_successful': True,
            'training_results': training_results,
            'processing_results': processing_results,
            'final_status': final_status
        }
    
    finally:
        pipeline.cleanup()
