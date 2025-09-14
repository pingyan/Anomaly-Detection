"""
Utility functions for generating sample data for testing and development.
"""

import random
from datetime import datetime, timedelta
from typing import List, Dict, Any
import json
from faker import Faker

fake = Faker()


def generate_sample_login_events(num_events: int = 1000, 
                               include_anomalies: bool = True,
                               anomaly_ratio: float = 0.1) -> List[Dict[str, Any]]:
    """
    Generate sample login events for testing.
    
    Args:
        num_events: Number of events to generate
        include_anomalies: Whether to include anomalous events
        anomaly_ratio: Ratio of anomalous events (0.0 to 1.0)
        
    Returns:
        List of login event dictionaries
    """
    events = []
    
    # Sample data pools
    login_types = ["i", "A", "R", "r", "k"]
    user_types = ["STANDARD", "GUEST", "CSP_LITE_PORTAL", "ADMIN"]
    log_record_types = ["L", "dffpg"]
    result_codes = ["0", "20010", "20037", "20038"]
    
    # Generate base events
    normal_events = int(num_events * (1 - anomaly_ratio if include_anomalies else 1.0))
    
    for i in range(normal_events):
        event = {
            "timestamp": fake.date_time_between(start_date='-30d', end_date='now').isoformat(),
            "organization_id": f"00D{fake.random_string(length=15, letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')}",
            "user_id": f"005{fake.random_string(length=15, letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')}",
            "user_agent": fake.user_agent(),
            "remote_addr": fake.ipv4(),
            "login_type": random.choice(login_types),
            "user_type": random.choice(user_types),
            "result_code": random.choices(result_codes, weights=[80, 10, 5, 5])[0],  # Mostly successful
            "log_record_type": random.choice(log_record_types),
            "sid_hash": fake.sha256()[:16],
            "login_url": fake.domain_name(),
            "uri": f"/services/{fake.word()}",
            "browser_id": fake.uuid4(),
            "login_sub_type": random.choice([None, "SSO", "SAML", "OAuth"])
        }
        events.append(event)
    
    # Generate anomalous events if requested
    if include_anomalies:
        anomalous_events = num_events - normal_events
        
        for i in range(anomalous_events):
            # Create different types of anomalies
            anomaly_type = random.choice([
                "credential_stuffing", "rapid_attempts", "geo_anomaly", 
                "user_agent_anomaly", "timing_anomaly"
            ])
            
            event = _generate_anomalous_event(anomaly_type)
            events.append(event)
    
    # Shuffle events to mix normal and anomalous
    random.shuffle(events)
    
    return events


def _generate_anomalous_event(anomaly_type: str) -> Dict[str, Any]:
    """Generate a specific type of anomalous event."""
    
    base_event = {
        "timestamp": fake.date_time_between(start_date='-7d', end_date='now').isoformat(),
        "organization_id": f"00D{fake.random_string(length=15, letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')}",
        "user_id": f"005{fake.random_string(length=15, letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')}",
        "user_agent": fake.user_agent(),
        "remote_addr": fake.ipv4(),
        "login_type": "i",
        "user_type": "STANDARD",
        "result_code": "20010",  # Failed login
        "log_record_type": "L",
        "sid_hash": fake.sha256()[:16],
        "login_url": fake.domain_name(),
        "uri": "/login",
        "browser_id": fake.uuid4(),
        "login_sub_type": None
    }
    
    if anomaly_type == "credential_stuffing":
        # High failure rate, automated user agent
        base_event.update({
            "user_agent": "python-requests/2.25.1",
            "result_code": "20010",  # Always failed
            "remote_addr": "192.168.1.100"  # Consistent IP
        })
    
    elif anomaly_type == "rapid_attempts":
        # Multiple rapid attempts
        base_event.update({
            "timestamp": (datetime.now() - timedelta(seconds=random.randint(1, 60))).isoformat(),
            "result_code": random.choice(["0", "20010"])
        })
    
    elif anomaly_type == "geo_anomaly":
        # Geographic anomaly (suspicious IP ranges)
        suspicious_ips = ["1.2.3.4", "5.6.7.8", "9.10.11.12"]
        base_event.update({
            "remote_addr": random.choice(suspicious_ips)
        })
    
    elif anomaly_type == "user_agent_anomaly":
        # Suspicious user agents
        suspicious_agents = [
            "BadBot/1.0", "curl/7.68.0", "wget/1.20.3", 
            "python-urllib/3.8", "Go-http-client/1.1"
        ]
        base_event.update({
            "user_agent": random.choice(suspicious_agents)
        })
    
    elif anomaly_type == "timing_anomaly":
        # Exact timing intervals (automation indicator)
        base_timestamp = datetime.now() - timedelta(hours=1)
        exact_interval = timedelta(seconds=10)  # Exactly 10 seconds apart
        base_event.update({
            "timestamp": (base_timestamp + exact_interval * random.randint(1, 10)).isoformat()
        })
    
    return base_event


def generate_training_dataset(output_path: str, 
                            num_events: int = 10000,
                            anomaly_ratio: float = 0.05) -> None:
    """
    Generate a complete training dataset and save to file.
    
    Args:
        output_path: Path to save the dataset
        num_events: Number of events to generate
        anomaly_ratio: Ratio of anomalous events
    """
    events = generate_sample_login_events(
        num_events=num_events,
        include_anomalies=True,
        anomaly_ratio=anomaly_ratio
    )
    
    with open(output_path, 'w') as f:
        for event in events:
            json.dump(event, f)
            f.write('\n')  # JSON Lines format
    
    print(f"Generated {num_events} events ({int(num_events * anomaly_ratio)} anomalous) saved to {output_path}")


def generate_test_dataset(output_path: str, 
                         num_events: int = 1000,
                         anomaly_ratio: float = 0.15) -> None:
    """
    Generate a test dataset with higher anomaly ratio.
    
    Args:
        output_path: Path to save the dataset
        num_events: Number of events to generate
        anomaly_ratio: Ratio of anomalous events
    """
    events = generate_sample_login_events(
        num_events=num_events,
        include_anomalies=True,
        anomaly_ratio=anomaly_ratio
    )
    
    with open(output_path, 'w') as f:
        for event in events:
            json.dump(event, f)
            f.write('\n')
    
    print(f"Generated test dataset with {num_events} events ({int(num_events * anomaly_ratio)} anomalous) saved to {output_path}")


def create_sample_datasets():
    """Create sample training and test datasets."""
    
    # Create training dataset (large, low anomaly ratio)
    generate_training_dataset(
        output_path="data/training_data.jsonl",
        num_events=10000,
        anomaly_ratio=0.05
    )
    
    # Create test dataset (smaller, higher anomaly ratio)
    generate_test_dataset(
        output_path="data/test_data.jsonl",
        num_events=1000,
        anomaly_ratio=0.15
    )
    
    print("Sample datasets created successfully!")


if __name__ == "__main__":
    create_sample_datasets()
