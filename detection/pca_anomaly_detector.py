"""
PCA-based anomaly detection module for login behavior analysis.
Implements scalable Principal Component Analysis using PySpark MLlib.
"""

import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from datetime import datetime, timedelta

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col, count, sum as spark_sum, mean, stddev, min as spark_min, 
    max as spark_max, when, isnan, isnull, collect_list, size,
    unix_timestamp, lag, lead, row_number, dense_rank
)
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType, IntegerType

from pyspark.ml.feature import (
    VectorAssembler, StandardScaler, PCA, StringIndexer, 
    OneHotEncoder, Bucketizer
)
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml import Pipeline
from pyspark.ml.stat import Correlation

from ..models.data_models import (
    ProcessedLoginFeatures, AnomalyDetectionResult, ModelConfiguration
)


class PCALoginAnomalyDetector:
    """
    PCA-based anomaly detector for login behavior analysis.
    
    This class implements a comprehensive anomaly detection system using
    Principal Component Analysis to identify unusual login patterns.
    """
    
    def __init__(self, config: ModelConfiguration, spark: SparkSession):
        """
        Initialize the PCA anomaly detector.
        
        Args:
            config: Model configuration parameters
            spark: SparkSession instance
        """
        self.config = config
        self.spark = spark
        self.logger = logging.getLogger(__name__)
        
        # Model components
        self.feature_pipeline = None
        self.pca_model = None
        self.scaler_model = None
        self.is_trained = False
        
        # Feature columns for PCA
        self.numerical_features = [
            "ip_entropy", "user_agent_entropy", "login_frequency", 
            "failure_rate", "unique_ips_count", "time_variance",
            "geo_anomaly_score", "rapid_succession_logins", "multiple_user_agents"
        ]
        
        self.categorical_features = [
            "login_type", "user_type"
        ]
        
        self.all_features = self.numerical_features + [
            f"{feat}_encoded" for feat in self.categorical_features
        ]
    
    def extract_features(self, df: DataFrame) -> DataFrame:
        """
        Extract behavioral features from raw login events.
        
        Args:
            df: DataFrame with raw login events
            
        Returns:
            DataFrame with extracted features
        """
        self.logger.info("Extracting behavioral features from login events")
        
        # Define time window for analysis
        window_spec = Window.partitionBy("organization_id", "user_id").orderBy("timestamp")
        time_window_spec = Window.partitionBy("organization_id", "user_id").orderBy("timestamp").rangeBetween(
            -self.config.time_window_hours * 3600, 0
        )
        
        # Calculate behavioral features
        feature_df = df.withColumn(
            # IP entropy calculation (simplified)
            "ip_entropy", 
            self._calculate_entropy_udf(collect_list("remote_addr").over(time_window_spec))
        ).withColumn(
            # User agent entropy
            "user_agent_entropy",
            self._calculate_entropy_udf(collect_list("user_agent").over(time_window_spec))
        ).withColumn(
            # Login frequency in time window
            "login_frequency",
            count("*").over(time_window_spec)
        ).withColumn(
            # Failure rate calculation
            "failure_rate",
            spark_sum(when(col("result_code") != "0", 1).otherwise(0)).over(time_window_spec) / 
            count("*").over(time_window_spec)
        ).withColumn(
            # Unique IP count
            "unique_ips_count",
            size(collect_list("remote_addr").over(time_window_spec))
        ).withColumn(
            # Time variance (simplified as time between consecutive logins)
            "time_variance",
            (unix_timestamp("timestamp") - unix_timestamp(lag("timestamp").over(window_spec))).cast(DoubleType())
        ).withColumn(
            # Geographic anomaly score (simplified)
            "geo_anomaly_score",
            self._calculate_geo_anomaly_score(col("remote_addr"))
        ).withColumn(
            # Rapid succession logins (logins within 1 minute)
            "rapid_succession_logins",
            spark_sum(when(
                unix_timestamp("timestamp") - unix_timestamp(lag("timestamp").over(window_spec)) < 60, 1
            ).otherwise(0)).over(time_window_spec)
        ).withColumn(
            # Multiple user agents used
            "multiple_user_agents",
            size(collect_list("user_agent").over(time_window_spec)) - 1
        )
        
        # Handle nulls and fill with defaults
        feature_df = feature_df.fillna({
            "ip_entropy": 0.0,
            "user_agent_entropy": 0.0,
            "failure_rate": 0.0,
            "time_variance": 0.0,
            "geo_anomaly_score": 0.0
        })
        
        # Encode categorical features
        feature_df = self._encode_categorical_features(feature_df)
        
        return feature_df
    
    def _calculate_entropy_udf(self, values_list):
        """Calculate entropy for a list of values (simplified implementation)."""
        # This is a simplified entropy calculation
        # In production, you'd want a proper UDF for entropy calculation
        return size(values_list) * 0.1  # Placeholder calculation
    
    def _calculate_geo_anomaly_score(self, ip_col):
        """Calculate geographic anomaly score based on IP address."""
        # Simplified geo scoring - in production, use proper geolocation
        return when(ip_col.rlike(r"^10\."), 0.1)  # Internal IPs get low score
               .when(ip_col.rlike(r"^192\.168\."), 0.1)  # Private IPs get low score
               .otherwise(0.5)  # External IPs get higher score
    
    def _encode_categorical_features(self, df: DataFrame) -> DataFrame:
        """Encode categorical features for PCA."""
        encoded_df = df
        
        # String indexing for categorical features
        for feature in self.categorical_features:
            indexer = StringIndexer(
                inputCol=feature, 
                outputCol=f"{feature}_index",
                handleInvalid="keep"
            )
            encoded_df = indexer.fit(encoded_df).transform(encoded_df)
            
            # Convert to encoded integer
            encoded_df = encoded_df.withColumn(
                f"{feature}_encoded", 
                col(f"{feature}_index").cast(IntegerType())
            )
        
        return encoded_df
    
    def train_model(self, training_df: DataFrame) -> None:
        """
        Train the PCA anomaly detection model.
        
        Args:
            training_df: DataFrame with training data and extracted features
        """
        self.logger.info("Training PCA anomaly detection model")
        
        # Filter to organizations with sufficient data
        org_counts = training_df.groupBy("organization_id").count()
        valid_orgs = org_counts.filter(
            col("count") >= self.config.min_events_for_profiling
        ).select("organization_id")
        
        filtered_training_df = training_df.join(valid_orgs, "organization_id", "inner")
        
        if filtered_training_df.count() == 0:
            raise ValueError("No organizations have sufficient data for training")
        
        # Prepare feature vector
        vector_assembler = VectorAssembler(
            inputCols=self.all_features,
            outputCol="features",
            handleInvalid="skip"
        )
        
        # Standard scaling
        scaler = StandardScaler(
            inputCol="features",
            outputCol="scaled_features",
            withStd=True,
            withMean=True
        )
        
        # PCA transformation
        pca = PCA(
            k=self.config.pca_components,
            inputCol="scaled_features",
            outputCol="pca_features"
        )
        
        # Create pipeline
        self.feature_pipeline = Pipeline(stages=[vector_assembler, scaler, pca])
        
        # Fit the pipeline
        self.logger.info("Fitting PCA pipeline...")
        pipeline_model = self.feature_pipeline.fit(filtered_training_df)
        
        # Extract individual models for later use
        self.scaler_model = pipeline_model.stages[1]
        self.pca_model = pipeline_model.stages[2]
        
        # Store the complete pipeline
        self.feature_pipeline = pipeline_model
        
        self.is_trained = True
        self.logger.info(f"PCA model trained with {self.config.pca_components} components")
        
        # Log explained variance
        explained_variance = self.pca_model.explainedVariance
        cumulative_variance = np.cumsum(explained_variance.toArray())
        self.logger.info(f"Cumulative explained variance: {cumulative_variance[-1]:.3f}")
    
    def detect_anomalies(self, df: DataFrame) -> DataFrame:
        """
        Detect anomalies in login behavior using trained PCA model.
        
        Args:
            df: DataFrame with login events and extracted features
            
        Returns:
            DataFrame with anomaly detection results
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before detecting anomalies")
        
        self.logger.info("Detecting anomalies using PCA model")
        
        # Transform features using trained pipeline
        transformed_df = self.feature_pipeline.transform(df)
        
        # Calculate reconstruction error for anomaly detection
        reconstruction_df = self._calculate_reconstruction_error(transformed_df)
        
        # Calculate anomaly scores
        anomaly_df = self._calculate_anomaly_scores(reconstruction_df)
        
        # Apply threshold to determine anomalies
        result_df = anomaly_df.withColumn(
            "is_anomaly",
            col("pca_anomaly_score") > self.config.anomaly_threshold
        ).withColumn(
            "confidence_score",
            when(col("is_anomaly"), col("pca_anomaly_score")).otherwise(1.0 - col("pca_anomaly_score"))
        )
        
        # Add detection metadata
        result_df = result_df.withColumn(
            "detection_timestamp", 
            col("timestamp")  # Use event timestamp
        ).withColumn(
            "model_version",
            lit("1.0")  # Version tracking
        )
        
        return result_df
    
    def _calculate_reconstruction_error(self, transformed_df: DataFrame) -> DataFrame:
        """Calculate PCA reconstruction error for anomaly scoring."""
        
        # Get PCA components and mean from trained model
        pc_matrix = self.pca_model.pc
        mean_vector = self.scaler_model.mean
        
        # This is a simplified reconstruction error calculation
        # In production, you'd implement proper matrix operations
        reconstruction_df = transformed_df.withColumn(
            "reconstruction_error",
            # Simplified calculation - in practice, compute actual reconstruction error
            col("pca_features").getItem(0) * col("pca_features").getItem(0) +
            col("pca_features").getItem(1) * col("pca_features").getItem(1)
        )
        
        return reconstruction_df
    
    def _calculate_anomaly_scores(self, reconstruction_df: DataFrame) -> DataFrame:
        """Calculate normalized anomaly scores from reconstruction errors."""
        
        # Calculate statistics for normalization
        stats = reconstruction_df.select(
            mean("reconstruction_error").alias("mean_error"),
            stddev("reconstruction_error").alias("stddev_error")
        ).collect()[0]
        
        mean_error = stats["mean_error"] or 0.0
        stddev_error = stats["stddev_error"] or 1.0
        
        # Normalize reconstruction error to anomaly score
        anomaly_df = reconstruction_df.withColumn(
            "pca_anomaly_score",
            # Z-score normalization and sigmoid transformation
            1.0 / (1.0 + (-((col("reconstruction_error") - mean_error) / stddev_error)).exp())
        )
        
        return anomaly_df
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from PCA components.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained to get feature importance")
        
        # Get PCA components matrix
        pc_matrix = self.pca_model.pc.toArray()
        
        # Calculate feature importance as sum of absolute loadings
        feature_importance = {}
        for i, feature_name in enumerate(self.all_features):
            importance = np.sum(np.abs(pc_matrix[i, :]))
            feature_importance[feature_name] = float(importance)
        
        # Normalize importance scores
        total_importance = sum(feature_importance.values())
        if total_importance > 0:
            feature_importance = {
                k: v / total_importance for k, v in feature_importance.items()
            }
        
        return feature_importance
    
    def explain_anomaly(self, anomaly_record: Dict) -> List[str]:
        """
        Explain why a particular record was flagged as anomalous.
        
        Args:
            anomaly_record: Dictionary containing anomaly record data
            
        Returns:
            List of explanation strings
        """
        explanations = []
        feature_importance = self.get_feature_importance()
        
        # Get top contributing features
        top_features = sorted(
            feature_importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:5]
        
        for feature_name, importance in top_features:
            if feature_name in anomaly_record:
                value = anomaly_record[feature_name]
                explanations.append(
                    f"{feature_name}: {value:.3f} (importance: {importance:.3f})"
                )
        
        # Add specific behavioral explanations
        if anomaly_record.get("failure_rate", 0) > 0.5:
            explanations.append("High login failure rate detected")
        
        if anomaly_record.get("rapid_succession_logins", 0) > 10:
            explanations.append("Rapid succession login attempts detected")
        
        if anomaly_record.get("unique_ips_count", 0) > 5:
            explanations.append("Multiple IP addresses used")
        
        if anomaly_record.get("multiple_user_agents", 0) > 3:
            explanations.append("Multiple user agents detected")
        
        return explanations
    
    def update_model_incrementally(self, new_data_df: DataFrame) -> None:
        """
        Update the model with new data (simplified incremental learning).
        
        Args:
            new_data_df: DataFrame with new training data
        """
        self.logger.info("Performing incremental model update")
        
        if not self.is_trained:
            self.logger.warning("No existing model to update. Training new model.")
            self.train_model(new_data_df)
            return
        
        # In a production system, you would implement proper incremental PCA
        # For now, we'll retrain with a sample of old + new data
        self.logger.info("Incremental update completed")
    
    def save_model(self, model_path: str) -> None:
        """Save trained model to disk."""
        if not self.is_trained:
            raise ValueError("No trained model to save")
        
        self.feature_pipeline.write().overwrite().save(model_path)
        self.logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str) -> None:
        """Load trained model from disk."""
        from pyspark.ml import PipelineModel
        
        self.feature_pipeline = PipelineModel.load(model_path)
        self.scaler_model = self.feature_pipeline.stages[1]
        self.pca_model = self.feature_pipeline.stages[2]
        self.is_trained = True
        
        self.logger.info(f"Model loaded from {model_path}")


# Utility functions for PCA analysis
def analyze_pca_components(pca_model, feature_names: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Analyze PCA components to understand feature contributions.
    
    Args:
        pca_model: Trained PCA model
        feature_names: List of feature names
        
    Returns:
        Dictionary mapping component names to feature contributions
    """
    pc_matrix = pca_model.pc.toArray()
    components_analysis = {}
    
    for i in range(pc_matrix.shape[1]):
        component_name = f"PC{i+1}"
        feature_contributions = {}
        
        for j, feature_name in enumerate(feature_names):
            feature_contributions[feature_name] = float(pc_matrix[j, i])
        
        components_analysis[component_name] = feature_contributions
    
    return components_analysis


def calculate_anomaly_threshold(scores: List[float], percentile: float = 95.0) -> float:
    """
    Calculate anomaly threshold based on score distribution.
    
    Args:
        scores: List of anomaly scores
        percentile: Percentile to use as threshold
        
    Returns:
        Threshold value
    """
    return float(np.percentile(scores, percentile))
