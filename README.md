# Simplified Login Anomaly Detection System

A modular, scalable login anomaly detection system built with PySpark and Pydantic, featuring PCA-based anomaly detection, credential stuffing pattern recognition, and block list integration.

## Features

- **PCA-Based Anomaly Detection**: Uses Principal Component Analysis to identify unusual login behavior patterns
- **Credential Stuffing Detection**: Specialized detection for credential stuffing attack patterns
- **Block List Integration**: Static file-based block list management with real-time filtering
- **Data Quality Validation**: Comprehensive data quality checks using Pydantic models
- **Scalable Architecture**: Built on PySpark for handling large-scale login data
- **Modular Design**: Clean separation of concerns for easy maintenance and extension

## Architecture

```
simplified_login_anomaly/
├── models/                 # Pydantic data models and validation
├── validation/            # Data quality validation modules
├── detection/             # Anomaly detection algorithms
├── security/              # Block list management
├── main/                  # Main pipeline orchestration
├── config/                # Configuration files
├── utils/                 # Utility functions and data generators
└── tests/                 # Test suite
```

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Generate Sample Data

```python
from simplified_login_anomaly.utils.data_generators import create_sample_datasets
create_sample_datasets()
```

### 3. Run the Pipeline

```python
from simplified_login_anomaly.main.login_anomaly_pipeline import LoginAnomalyPipeline
from simplified_login_anomaly.models.data_models import ModelConfiguration

# Load configuration
config = ModelConfiguration(
    pca_components=10,
    anomaly_threshold=0.8,
    credential_stuffing_threshold=0.7,
    block_list_path="config/sample_blocklist.json"
)

# Initialize pipeline
pipeline = LoginAnomalyPipeline(config)

# Train models
training_results = pipeline.train_models("data/training_data.jsonl")

# Process events
results = pipeline.process_login_events("data/test_data.jsonl", "output/results.parquet")

print(f"Detected {results['statistics']['anomalies_detected']} anomalies")
```

## Configuration

### Model Configuration

The system uses Pydantic models for configuration validation:

```python
config = ModelConfiguration(
    # PCA Configuration
    pca_components=10,                    # Number of PCA components
    variance_threshold=0.95,              # Variance explained threshold
    
    # Detection Thresholds
    anomaly_threshold=0.8,                # PCA anomaly threshold
    credential_stuffing_threshold=0.7,    # Credential stuffing threshold
    
    # Data Processing
    min_events_for_profiling=7,           # Minimum events for org profiling
    time_window_hours=24,                 # Analysis time window
    
    # Block List
    block_list_path="config/blocklist.json",
    block_list_refresh_interval=3600,
    
    # Spark Configuration
    spark_app_name="LoginAnomalyDetection",
    spark_master="local[*]"
)
```

### Block List Configuration

Block lists are managed through JSON configuration files:

```json
{
  "block_list_entries": [
    {
      "entry_type": "ip_address",
      "value": "192.168.1.100",
      "reason": "Known malicious IP",
      "severity": "HIGH",
      "is_active": true
    },
    {
      "entry_type": "user_agent",
      "value": "BadBot/1.0",
      "reason": "Automated bot activity",
      "severity": "MEDIUM",
      "is_active": true
    }
  ]
}
```

## Detection Methods

### 1. PCA-Based Anomaly Detection

- **Feature Extraction**: Behavioral features from login patterns
- **Dimensionality Reduction**: PCA for noise reduction and pattern identification
- **Anomaly Scoring**: Reconstruction error-based scoring
- **Threshold-Based Detection**: Configurable thresholds for anomaly classification

### 2. Credential Stuffing Detection

Identifies patterns characteristic of credential stuffing attacks:

- **Volume-Based Signals**: High failure rates, rapid attempts
- **Pattern-Based Signals**: Sequential usernames, automated timing
- **Infrastructure Signals**: Multiple user agents, IP rotation
- **Behavioral Signals**: No successful sessions, uniform patterns

### 3. Block List Filtering

- **Multi-Type Support**: IP addresses, user agents, domains, user IDs
- **Real-Time Application**: Efficient Spark-based filtering
- **Dynamic Management**: Runtime updates and validation

## Data Quality

The system includes comprehensive data quality validation:

- **Schema Validation**: Ensures correct data types and structure
- **Format Validation**: IP addresses, Salesforce IDs, timestamps
- **Business Rule Validation**: Login types, user types, result codes
- **Consistency Checks**: Duplicate detection, relationship validation
- **Outlier Detection**: Statistical outlier identification

## Example Usage

### Training Models

```python
# Initialize pipeline
pipeline = LoginAnomalyPipeline(config)

# Train with historical data
training_results = pipeline.train_models("historical_logins.jsonl")

# Save trained models
pipeline.save_models("models/trained_model")
```

### Processing Events

```python
# Load pre-trained models
pipeline.load_models("models/trained_model")

# Process new login events
results = pipeline.process_login_events(
    input_data_path="new_logins.jsonl",
    output_path="results/anomaly_results.parquet"
)

# Get pipeline status
status = pipeline.get_pipeline_status()
print(f"Processed {status['cumulative_statistics']['total_events_processed']} events")
```

### Block List Management

```python
from simplified_login_anomaly.security.blocklist_manager import BlockListManager

# Initialize block list manager
blocklist = BlockListManager(spark, "config/blocklist.json")

# Check if IP is blocked
is_blocked, reason = blocklist.is_blocked("ip_address", "192.168.1.100")

# Apply to DataFrame
filtered_df = blocklist.apply_block_list_to_dataframe(login_df)
```

## Performance Considerations

- **Spark Optimization**: Configured for adaptive query execution and columnar processing
- **Memory Management**: Efficient feature extraction and model training
- **Scalability**: Designed to handle millions of login events
- **Caching**: Strategic caching of frequently accessed data

## Monitoring and Alerting

The system provides comprehensive monitoring capabilities:

- **Processing Statistics**: Event counts, detection rates, performance metrics
- **Data Quality Metrics**: Completeness, validity, consistency scores
- **Model Performance**: Feature importance, anomaly score distributions
- **Block List Statistics**: Entry counts, application rates

## Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=simplified_login_anomaly tests/

# Run specific test module
pytest tests/test_pca_detector.py
```

## Contributing

1. Follow the modular architecture patterns
2. Add comprehensive tests for new features
3. Update documentation for API changes
4. Use Pydantic models for data validation
5. Maintain PySpark compatibility

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions or issues, please refer to the documentation or create an issue in the project repository.
