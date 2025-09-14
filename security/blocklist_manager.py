"""
Block list management module for login anomaly detection.
Provides functionality to load, manage, and check against security block lists.
"""

import logging
import csv
import json
from typing import Dict, List, Set, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import threading
from dataclasses import dataclass, asdict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, broadcast, when, lit
from pyspark.sql.types import StructType, StructField, StringType, BooleanType, TimestampType

from ..models.data_models import BlockListEntry


@dataclass
class BlockListStats:
    """Statistics about block list usage."""
    total_entries: int
    active_entries: int
    entries_by_type: Dict[str, int]
    last_updated: datetime
    total_blocks_applied: int


class BlockListManager:
    """
    Manages security block lists for login anomaly detection.
    
    Supports multiple block list types (IP, user agent, domain, etc.)
    and provides efficient checking against large datasets using Spark.
    """
    
    def __init__(self, spark: SparkSession, config_path: Optional[str] = None):
        """
        Initialize the block list manager.
        
        Args:
            spark: SparkSession instance
            config_path: Path to block list configuration file
        """
        self.spark = spark
        self.logger = logging.getLogger(__name__)
        self.config_path = config_path
        
        # Block list storage
        self.block_lists: Dict[str, Set[str]] = {
            'ip_address': set(),
            'user_agent': set(),
            'user_id': set(),
            'organization_id': set(),
            'domain': set()
        }
        
        # Block list metadata
        self.block_list_metadata: Dict[str, List[BlockListEntry]] = {}
        self.last_refresh = {}
        self.refresh_intervals = {}
        
        # Statistics tracking
        self.stats = BlockListStats(
            total_entries=0,
            active_entries=0,
            entries_by_type={},
            last_updated=datetime.utcnow(),
            total_blocks_applied=0
        )
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Load initial block lists
        if config_path:
            self.load_block_lists_from_config(config_path)
    
    def load_block_lists_from_config(self, config_path: str) -> None:
        """
        Load block lists from configuration file.
        
        Args:
            config_path: Path to configuration file (JSON or CSV)
        """
        self.logger.info(f"Loading block lists from configuration: {config_path}")
        
        config_file = Path(config_path)
        
        if not config_file.exists():
            self.logger.warning(f"Block list configuration file not found: {config_path}")
            return
        
        try:
            if config_file.suffix.lower() == '.json':
                self._load_json_config(config_file)
            elif config_file.suffix.lower() == '.csv':
                self._load_csv_config(config_file)
            else:
                raise ValueError(f"Unsupported configuration file format: {config_file.suffix}")
                
            self._update_statistics()
            self.logger.info(f"Successfully loaded block lists with {self.stats.total_entries} entries")
            
        except Exception as e:
            self.logger.error(f"Error loading block list configuration: {e}")
            raise
    
    def _load_json_config(self, config_file: Path) -> None:
        """Load block list from JSON configuration file."""
        with open(config_file, 'r') as f:
            config_data = json.load(f)
        
        for entry_data in config_data.get('block_list_entries', []):
            try:
                entry = BlockListEntry(**entry_data)
                self.add_block_list_entry(entry)
            except Exception as e:
                self.logger.warning(f"Invalid block list entry: {entry_data}, error: {e}")
    
    def _load_csv_config(self, config_file: Path) -> None:
        """Load block list from CSV configuration file."""
        with open(config_file, 'r', newline='') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                try:
                    # Convert string boolean values
                    row['is_active'] = row.get('is_active', 'true').lower() == 'true'
                    
                    # Parse datetime if present
                    if 'created_date' in row and row['created_date']:
                        row['created_date'] = datetime.fromisoformat(row['created_date'])
                    
                    entry = BlockListEntry(**row)
                    self.add_block_list_entry(entry)
                    
                except Exception as e:
                    self.logger.warning(f"Invalid block list entry in CSV: {row}, error: {e}")
    
    def add_block_list_entry(self, entry: BlockListEntry) -> None:
        """
        Add a new entry to the block list.
        
        Args:
            entry: BlockListEntry to add
        """
        with self._lock:
            entry_type = entry.entry_type
            
            # Initialize metadata storage if needed
            if entry_type not in self.block_list_metadata:
                self.block_list_metadata[entry_type] = []
            
            # Add to metadata
            self.block_list_metadata[entry_type].append(entry)
            
            # Add to quick lookup set if active
            if entry.is_active:
                if entry_type not in self.block_lists:
                    self.block_lists[entry_type] = set()
                self.block_lists[entry_type].add(entry.value)
            
            self.logger.debug(f"Added block list entry: {entry_type}={entry.value}")
    
    def remove_block_list_entry(self, entry_type: str, value: str) -> bool:
        """
        Remove an entry from the block list.
        
        Args:
            entry_type: Type of entry to remove
            value: Value to remove
            
        Returns:
            True if entry was removed, False if not found
        """
        with self._lock:
            removed = False
            
            # Remove from quick lookup
            if entry_type in self.block_lists and value in self.block_lists[entry_type]:
                self.block_lists[entry_type].remove(value)
                removed = True
            
            # Remove from metadata
            if entry_type in self.block_list_metadata:
                self.block_list_metadata[entry_type] = [
                    entry for entry in self.block_list_metadata[entry_type]
                    if entry.value != value
                ]
            
            if removed:
                self.logger.info(f"Removed block list entry: {entry_type}={value}")
            
            return removed
    
    def is_blocked(self, entry_type: str, value: str) -> Tuple[bool, Optional[str]]:
        """
        Check if a value is in the block list.
        
        Args:
            entry_type: Type of entry to check
            value: Value to check
            
        Returns:
            Tuple of (is_blocked, reason)
        """
        with self._lock:
            if entry_type not in self.block_lists:
                return False, None
            
            if value in self.block_lists[entry_type]:
                # Find the reason from metadata
                reason = "Blocked by security policy"
                if entry_type in self.block_list_metadata:
                    for entry in self.block_list_metadata[entry_type]:
                        if entry.value == value and entry.is_active:
                            reason = entry.reason
                            break
                
                return True, reason
            
            return False, None
    
    def apply_block_list_to_dataframe(self, df: DataFrame) -> DataFrame:
        """
        Apply block list filtering to a Spark DataFrame.
        
        Args:
            df: Input DataFrame to filter
            
        Returns:
            DataFrame with block list flags added
        """
        self.logger.info("Applying block list filtering to DataFrame")
        
        result_df = df
        blocks_applied = 0
        
        # Create broadcast variables for efficient joins
        with self._lock:
            for entry_type, blocked_values in self.block_lists.items():
                if not blocked_values:
                    continue
                
                # Map entry types to DataFrame columns
                column_mapping = {
                    'ip_address': 'remote_addr',
                    'user_agent': 'user_agent',
                    'user_id': 'user_id',
                    'organization_id': 'organization_id',
                    'domain': 'login_url'
                }
                
                if entry_type not in column_mapping:
                    continue
                
                column_name = column_mapping[entry_type]
                
                # Skip if column doesn't exist in DataFrame
                if column_name not in df.columns:
                    continue
                
                # Create block list DataFrame
                block_list_data = [(value,) for value in blocked_values]
                block_list_schema = StructType([
                    StructField(f"blocked_{column_name}", StringType(), False)
                ])
                
                block_list_df = self.spark.createDataFrame(block_list_data, block_list_schema)
                block_list_df = broadcast(block_list_df)  # Broadcast for efficiency
                
                # Add block flag
                result_df = result_df.withColumn(
                    f"is_blocked_{entry_type}",
                    col(column_name).isin(*blocked_values)
                )
                
                blocks_applied += len(blocked_values)
        
        # Add overall block flag
        block_columns = [col_name for col_name in result_df.columns if col_name.startswith("is_blocked_")]
        
        if block_columns:
            # Create overall blocked flag
            block_condition = col(block_columns[0])
            for block_col in block_columns[1:]:
                block_condition = block_condition | col(block_col)
            
            result_df = result_df.withColumn("is_blocked", block_condition)
            
            # Add block reason
            result_df = result_df.withColumn(
                "block_reason",
                when(col("is_blocked"), "Matched security block list").otherwise(None)
            )
        else:
            # No block lists applied
            result_df = result_df.withColumn("is_blocked", lit(False))
            result_df = result_df.withColumn("block_reason", lit(None))
        
        # Update statistics
        with self._lock:
            self.stats.total_blocks_applied += blocks_applied
        
        self.logger.info(f"Applied {blocks_applied} block list entries to DataFrame")
        return result_df
    
    def refresh_block_lists(self) -> None:
        """Refresh block lists from their sources."""
        self.logger.info("Refreshing block lists")
        
        if self.config_path:
            try:
                # Clear existing lists
                with self._lock:
                    self.block_lists.clear()
                    self.block_list_metadata.clear()
                
                # Reload from configuration
                self.load_block_lists_from_config(self.config_path)
                
                # Update refresh timestamp
                with self._lock:
                    self.last_refresh[self.config_path] = datetime.utcnow()
                
                self.logger.info("Block lists refreshed successfully")
                
            except Exception as e:
                self.logger.error(f"Error refreshing block lists: {e}")
    
    def get_block_list_statistics(self) -> BlockListStats:
        """Get current block list statistics."""
        with self._lock:
            return BlockListStats(
                total_entries=self.stats.total_entries,
                active_entries=self.stats.active_entries,
                entries_by_type=self.stats.entries_by_type.copy(),
                last_updated=self.stats.last_updated,
                total_blocks_applied=self.stats.total_blocks_applied
            )
    
    def _update_statistics(self) -> None:
        """Update internal statistics."""
        with self._lock:
            total_entries = 0
            active_entries = 0
            entries_by_type = {}
            
            for entry_type, entries in self.block_list_metadata.items():
                type_count = len(entries)
                active_count = sum(1 for entry in entries if entry.is_active)
                
                total_entries += type_count
                active_entries += active_count
                entries_by_type[entry_type] = type_count
            
            self.stats.total_entries = total_entries
            self.stats.active_entries = active_entries
            self.stats.entries_by_type = entries_by_type
            self.stats.last_updated = datetime.utcnow()
    
    def export_block_list(self, output_path: str, format: str = 'json') -> None:
        """
        Export current block list to file.
        
        Args:
            output_path: Path to output file
            format: Export format ('json' or 'csv')
        """
        self.logger.info(f"Exporting block list to {output_path} in {format} format")
        
        with self._lock:
            all_entries = []
            for entries in self.block_list_metadata.values():
                all_entries.extend(entries)
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == 'json':
            export_data = {
                'export_timestamp': datetime.utcnow().isoformat(),
                'total_entries': len(all_entries),
                'block_list_entries': [asdict(entry) for entry in all_entries]
            }
            
            with open(output_file, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
        
        elif format.lower() == 'csv':
            with open(output_file, 'w', newline='') as f:
                if all_entries:
                    fieldnames = list(asdict(all_entries[0]).keys())
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    
                    for entry in all_entries:
                        writer.writerow(asdict(entry))
        
        else:
            raise ValueError(f"Unsupported export format: {format}")
        
        self.logger.info(f"Block list exported successfully: {len(all_entries)} entries")
    
    def validate_block_list_integrity(self) -> List[str]:
        """
        Validate block list integrity and return any issues found.
        
        Returns:
            List of validation issues
        """
        issues = []
        
        with self._lock:
            # Check for duplicate entries
            all_values = {}
            for entry_type, entries in self.block_list_metadata.items():
                for entry in entries:
                    key = f"{entry_type}:{entry.value}"
                    if key in all_values:
                        issues.append(f"Duplicate entry found: {key}")
                    all_values[key] = entry
            
            # Check for inactive entries that are still in quick lookup
            for entry_type, values in self.block_lists.items():
                if entry_type in self.block_list_metadata:
                    active_values = {
                        entry.value for entry in self.block_list_metadata[entry_type]
                        if entry.is_active
                    }
                    
                    for value in values:
                        if value not in active_values:
                            issues.append(f"Inactive entry in quick lookup: {entry_type}:{value}")
            
            # Check for missing metadata
            for entry_type, values in self.block_lists.items():
                if entry_type not in self.block_list_metadata:
                    issues.append(f"Missing metadata for block list type: {entry_type}")
        
        return issues


# Utility functions for block list management
def create_sample_block_list_config(output_path: str) -> None:
    """
    Create a sample block list configuration file.
    
    Args:
        output_path: Path where to create the sample file
    """
    sample_entries = [
        {
            "entry_type": "ip_address",
            "value": "192.168.1.100",
            "reason": "Known malicious IP",
            "severity": "HIGH",
            "is_active": True
        },
        {
            "entry_type": "user_agent",
            "value": "BadBot/1.0",
            "reason": "Automated bot activity",
            "severity": "MEDIUM",
            "is_active": True
        },
        {
            "entry_type": "domain",
            "value": "malicious-domain.com",
            "reason": "Phishing domain",
            "severity": "HIGH",
            "is_active": True
        }
    ]
    
    config_data = {
        "description": "Sample block list configuration",
        "created": datetime.utcnow().isoformat(),
        "block_list_entries": sample_entries
    }
    
    with open(output_path, 'w') as f:
        json.dump(config_data, f, indent=2)


def merge_block_lists(primary_path: str, secondary_path: str, output_path: str) -> None:
    """
    Merge two block list configuration files.
    
    Args:
        primary_path: Path to primary block list
        secondary_path: Path to secondary block list
        output_path: Path for merged output
    """
    # Load both configurations
    with open(primary_path, 'r') as f:
        primary_config = json.load(f)
    
    with open(secondary_path, 'r') as f:
        secondary_config = json.load(f)
    
    # Merge entries
    merged_entries = primary_config.get('block_list_entries', [])
    merged_entries.extend(secondary_config.get('block_list_entries', []))
    
    # Remove duplicates based on entry_type and value
    seen = set()
    unique_entries = []
    
    for entry in merged_entries:
        key = f"{entry['entry_type']}:{entry['value']}"
        if key not in seen:
            seen.add(key)
            unique_entries.append(entry)
    
    # Create merged configuration
    merged_config = {
        "description": "Merged block list configuration",
        "created": datetime.utcnow().isoformat(),
        "primary_source": primary_path,
        "secondary_source": secondary_path,
        "total_entries": len(unique_entries),
        "block_list_entries": unique_entries
    }
    
    # Save merged configuration
    with open(output_path, 'w') as f:
        json.dump(merged_config, f, indent=2)
