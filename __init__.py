"""
Simplified Login Anomaly Detection System

A modular, scalable login anomaly detection system built with PySpark and Pydantic.
Features PCA-based anomaly detection, credential stuffing pattern recognition,
and block list integration.
"""

__version__ = "1.0.0"
__author__ = "Security Analytics Team"
__description__ = "Simplified Login Anomaly Detection System"

# Main pipeline class for easy imports
from .main.login_anomaly_pipeline import LoginAnomalyPipeline

# Configuration and data models
from .models.data_models import (
    ModelConfiguration,
    RawLoginEvent,
    ProcessedLoginFeatures,
    AnomalyDetectionResult,
    DataQualityReport
)

# Utility functions
from .main.login_anomaly_pipeline import (
    create_default_configuration,
    run_pipeline_from_config
)

__all__ = [
    "LoginAnomalyPipeline",
    "ModelConfiguration", 
    "RawLoginEvent",
    "ProcessedLoginFeatures",
    "AnomalyDetectionResult",
    "DataQualityReport",
    "create_default_configuration",
    "run_pipeline_from_config"
]
