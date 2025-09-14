#!/usr/bin/env python3
"""
Example usage of the Simplified Login Anomaly Detection System.

This script demonstrates how to use the system for training models,
processing login events, and detecting anomalies.
"""

import json
import logging
from pathlib import Path
from datetime import datetime

from simplified_login_anomaly import (
    LoginAnomalyPipeline,
    ModelConfiguration,
    create_default_configuration
)
from simplified_login_anomaly.utils.data_generators import create_sample_datasets


def setup_logging():
    """Setup logging for the example."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def create_sample_data():
    """Create sample datasets for demonstration."""
    print("Creating sample datasets...")
    
    # Create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Generate sample datasets
    create_sample_datasets()
    
    print("Sample datasets created in 'data/' directory")


def example_basic_usage():
    """Demonstrate basic usage of the pipeline."""
    print("\n=== Basic Usage Example ===")
    
    # Create configuration
    config = create_default_configuration()
    config.block_list_path = "simplified_login_anomaly/config/sample_blocklist.json"
    
    # Initialize pipeline
    pipeline = LoginAnomalyPipeline(config)
    
    try:
        print("Training models...")
        training_results = pipeline.train_models("data/training_data.jsonl")
        
        print(f"Training completed:")
        print(f"  - Records processed: {training_results['training_data_records']}")
        print(f"  - Data quality score: {training_results['data_quality_score']:.3f}")
        print(f"  - PCA components: {training_results['pca_components']}")
        
        print("\nProcessing login events...")
        processing_results = pipeline.process_login_events(
            "data/test_data.jsonl",
            "output/anomaly_results.parquet"
        )
        
        print(f"Processing completed:")
        stats = processing_results['statistics']
        print(f"  - Total events: {stats['total_records']}")
        print(f"  - Anomalies detected: {stats['anomalies_detected']}")
        print(f"  - Credential stuffing detected: {stats['credential_stuffing_detected']}")
        print(f"  - Blocked events: {stats['blocked_events']}")
        print(f"  - Overall anomaly rate: {stats['overall_anomaly_rate']:.3%}")
        
        # Get pipeline status
        status = pipeline.get_pipeline_status()
        print(f"\nPipeline Status:")
        print(f"  - Is trained: {status['pipeline_status']['is_trained']}")
        print(f"  - Total events processed: {status['cumulative_statistics']['total_events_processed']}")
        
    finally:
        pipeline.cleanup()


def example_custom_configuration():
    """Demonstrate custom configuration usage."""
    print("\n=== Custom Configuration Example ===")
    
    # Create custom configuration
    custom_config = ModelConfiguration(
        pca_components=15,  # More components for better accuracy
        variance_threshold=0.98,  # Higher variance threshold
        anomaly_threshold=0.85,  # Higher anomaly threshold (less sensitive)
        credential_stuffing_threshold=0.6,  # Lower threshold (more sensitive)
        min_events_for_profiling=10,  # Require more events for profiling
        time_window_hours=48,  # Longer time window
        enable_geo_features=True,
        enable_temporal_features=True,
        block_list_path="simplified_login_anomaly/config/sample_blocklist.json",
        spark_app_name="CustomLoginAnomalyDetection",
        spark_master="local[*]"
    )
    
    pipeline = LoginAnomalyPipeline(custom_config)
    
    try:
        print("Training with custom configuration...")
        training_results = pipeline.train_models("data/training_data.jsonl")
        
        print(f"Custom training completed:")
        print(f"  - PCA components: {custom_config.pca_components}")
        print(f"  - Anomaly threshold: {custom_config.anomaly_threshold}")
        print(f"  - Time window: {custom_config.time_window_hours} hours")
        
        # Save the trained model
        model_path = "models/custom_model"
        pipeline.save_models(model_path)
        print(f"Model saved to: {model_path}")
        
    finally:
        pipeline.cleanup()


def example_model_persistence():
    """Demonstrate model saving and loading."""
    print("\n=== Model Persistence Example ===")
    
    config = create_default_configuration()
    config.block_list_path = "simplified_login_anomaly/config/sample_blocklist.json"
    
    # Train and save model
    pipeline1 = LoginAnomalyPipeline(config)
    
    try:
        print("Training and saving model...")
        pipeline1.train_models("data/training_data.jsonl")
        pipeline1.save_models("models/persistent_model")
        print("Model saved successfully")
        
    finally:
        pipeline1.cleanup()
    
    # Load model in new pipeline
    pipeline2 = LoginAnomalyPipeline(config)
    
    try:
        print("Loading saved model...")
        pipeline2.load_models("models/persistent_model")
        print("Model loaded successfully")
        
        # Process events with loaded model
        results = pipeline2.process_login_events("data/test_data.jsonl")
        print(f"Processed {results['statistics']['total_records']} events with loaded model")
        
    finally:
        pipeline2.cleanup()


def example_batch_processing():
    """Demonstrate batch processing of multiple files."""
    print("\n=== Batch Processing Example ===")
    
    config = create_default_configuration()
    config.block_list_path = "simplified_login_anomaly/config/sample_blocklist.json"
    
    pipeline = LoginAnomalyPipeline(config)
    
    try:
        # Train once
        print("Training model for batch processing...")
        pipeline.train_models("data/training_data.jsonl")
        
        # Process multiple batches
        batch_files = ["data/test_data.jsonl"]  # In real usage, you'd have multiple files
        
        total_processed = 0
        total_anomalies = 0
        
        for i, batch_file in enumerate(batch_files):
            print(f"Processing batch {i+1}/{len(batch_files)}: {batch_file}")
            
            results = pipeline.process_login_events(
                batch_file,
                f"output/batch_{i+1}_results.parquet"
            )
            
            stats = results['statistics']
            total_processed += stats['total_records']
            total_anomalies += stats['overall_anomalies']
            
            print(f"  - Events: {stats['total_records']}")
            print(f"  - Anomalies: {stats['overall_anomalies']}")
        
        print(f"\nBatch processing summary:")
        print(f"  - Total events processed: {total_processed}")
        print(f"  - Total anomalies detected: {total_anomalies}")
        print(f"  - Overall anomaly rate: {total_anomalies/total_processed:.3%}")
        
        # Get final pipeline statistics
        final_status = pipeline.get_pipeline_status()
        print(f"  - Pipeline runs: {final_status['cumulative_statistics']['pipeline_runs']}")
        
    finally:
        pipeline.cleanup()


def example_configuration_from_file():
    """Demonstrate loading configuration from file."""
    print("\n=== Configuration from File Example ===")
    
    # Create a custom configuration file
    config_data = {
        "pca_components": 12,
        "variance_threshold": 0.96,
        "anomaly_threshold": 0.75,
        "credential_stuffing_threshold": 0.65,
        "min_events_for_profiling": 8,
        "time_window_hours": 36,
        "enable_geo_features": True,
        "enable_temporal_features": True,
        "block_list_path": "simplified_login_anomaly/config/sample_blocklist.json",
        "block_list_refresh_interval": 1800,
        "spark_app_name": "FileConfiguredPipeline",
        "spark_master": "local[*]"
    }
    
    # Save configuration to file
    config_dir = Path("config")
    config_dir.mkdir(exist_ok=True)
    config_file = config_dir / "custom_config.json"
    
    with open(config_file, 'w') as f:
        json.dump(config_data, f, indent=2)
    
    print(f"Configuration saved to: {config_file}")
    
    # Load configuration from file
    with open(config_file, 'r') as f:
        loaded_config_data = json.load(f)
    
    config = ModelConfiguration(**loaded_config_data)
    
    pipeline = LoginAnomalyPipeline(config)
    
    try:
        print("Using configuration from file...")
        training_results = pipeline.train_models("data/training_data.jsonl")
        
        print(f"Training with file configuration:")
        print(f"  - PCA components: {config.pca_components}")
        print(f"  - Time window: {config.time_window_hours} hours")
        print(f"  - Records processed: {training_results['training_data_records']}")
        
    finally:
        pipeline.cleanup()


def main():
    """Run all examples."""
    setup_logging()
    
    print("Simplified Login Anomaly Detection System - Examples")
    print("=" * 60)
    
    # Create output directories
    Path("output").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    
    # Create sample data if it doesn't exist
    if not Path("data/training_data.jsonl").exists():
        create_sample_data()
    
    # Run examples
    try:
        example_basic_usage()
        example_custom_configuration()
        example_model_persistence()
        example_batch_processing()
        example_configuration_from_file()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("\nGenerated files:")
        print("  - data/: Sample datasets")
        print("  - output/: Anomaly detection results")
        print("  - models/: Trained model files")
        print("  - config/: Configuration files")
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        raise


if __name__ == "__main__":
    main()
