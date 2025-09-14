"""
Credential stuffing pattern detection module.
Identifies patterns that resemble credential stuffing attacks in login data.
"""

import logging
from typing import Dict, List, Tuple, Optional, Set
from datetime import datetime, timedelta
from dataclasses import dataclass

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col, count, sum as spark_sum, mean, stddev, min as spark_min, 
    max as spark_max, when, isnan, isnull, collect_list, size,
    unix_timestamp, lag, lead, row_number, dense_rank, first, last,
    desc, asc, window, approx_count_distinct, lit, array
)
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType, IntegerType, BooleanType

from ..models.data_models import ModelConfiguration


@dataclass
class CredentialStuffingSignals:
    """Signals that indicate potential credential stuffing activity."""
    
    # Volume-based signals
    high_failure_rate: bool = False
    rapid_login_attempts: bool = False
    burst_activity: bool = False
    
    # Pattern-based signals
    sequential_usernames: bool = False
    common_passwords: bool = False
    automated_timing: bool = False
    
    # Infrastructure signals
    multiple_user_agents: bool = False
    ip_rotation: bool = False
    geo_hopping: bool = False
    
    # Behavioral signals
    no_successful_sessions: bool = False
    immediate_logouts: bool = False
    uniform_request_patterns: bool = False
    
    # Confidence metrics
    overall_confidence: float = 0.0
    signal_count: int = 0
    risk_score: float = 0.0


class CredentialStuffingDetector:
    """
    Detects credential stuffing patterns in login behavior.
    
    This class analyzes login patterns to identify potential credential stuffing
    attacks based on various behavioral and technical indicators.
    """
    
    def __init__(self, config: ModelConfiguration, spark: SparkSession):
        """
        Initialize the credential stuffing detector.
        
        Args:
            config: Model configuration parameters
            spark: SparkSession instance
        """
        self.config = config
        self.spark = spark
        self.logger = logging.getLogger(__name__)
        
        # Detection thresholds
        self.thresholds = {
            'failure_rate': 0.8,  # 80% failure rate threshold
            'rapid_attempts': 10,  # 10+ attempts in short time
            'burst_window_minutes': 5,  # 5-minute burst window
            'user_agent_diversity': 3,  # 3+ different user agents
            'ip_diversity': 2,  # 2+ different IPs
            'timing_variance': 0.1,  # Low timing variance indicates automation
            'session_duration': 30,  # Sessions shorter than 30 seconds
            'geo_distance_km': 1000,  # Geographic jumps > 1000km
        }
        
        # Known credential stuffing patterns
        self.known_patterns = {
            'common_user_agents': {
                'python-requests', 'curl/', 'wget/', 'httpclient',
                'okhttp', 'apache-httpclient', 'java/', 'go-http-client'
            },
            'suspicious_timing_patterns': [
                # Patterns indicating automated behavior (in seconds)
                1.0, 2.0, 5.0, 10.0  # Exact intervals
            ]
        }
    
    def detect_credential_stuffing_patterns(self, df: DataFrame) -> DataFrame:
        """
        Detect credential stuffing patterns in login data.
        
        Args:
            df: DataFrame with login events
            
        Returns:
            DataFrame with credential stuffing detection results
        """
        self.logger.info("Detecting credential stuffing patterns")
        
        # Analyze patterns at different granularities
        user_level_signals = self._analyze_user_level_patterns(df)
        ip_level_signals = self._analyze_ip_level_patterns(df)
        org_level_signals = self._analyze_org_level_patterns(df)
        
        # Combine signals for comprehensive detection
        combined_signals = self._combine_detection_signals(
            df, user_level_signals, ip_level_signals, org_level_signals
        )
        
        # Calculate final credential stuffing scores
        result_df = self._calculate_credential_stuffing_scores(combined_signals)
        
        return result_df
    
    def _analyze_user_level_patterns(self, df: DataFrame) -> DataFrame:
        """Analyze credential stuffing patterns at user level."""
        self.logger.debug("Analyzing user-level credential stuffing patterns")
        
        # Define time windows for analysis
        user_window = Window.partitionBy("user_id").orderBy("timestamp")
        user_time_window = Window.partitionBy("user_id").orderBy("timestamp").rangeBetween(
            -3600, 0  # 1-hour window
        )
        
        user_patterns = df.groupBy("user_id").agg(
            # Volume metrics
            count("*").alias("total_attempts"),
            spark_sum(when(col("result_code") != "0", 1).otherwise(0)).alias("failed_attempts"),
            approx_count_distinct("remote_addr").alias("unique_ips"),
            approx_count_distinct("user_agent").alias("unique_user_agents"),
            
            # Timing metrics
            (max("timestamp").cast("long") - min("timestamp").cast("long")).alias("session_duration"),
            stddev(unix_timestamp("timestamp")).alias("timing_variance"),
            
            # Success metrics
            spark_sum(when(col("result_code") == "0", 1).otherwise(0)).alias("successful_logins"),
            
            # Pattern metrics
            collect_list("user_agent").alias("user_agents_list"),
            collect_list("remote_addr").alias("ip_addresses_list")
        ).withColumn(
            # Calculate failure rate
            "failure_rate",
            col("failed_attempts").cast(DoubleType()) / col("total_attempts").cast(DoubleType())
        ).withColumn(
            # Detect rapid attempts (high frequency in short time)
            "rapid_attempts",
            col("total_attempts") > self.thresholds['rapid_attempts']
        ).withColumn(
            # Detect multiple infrastructure usage
            "multiple_user_agents",
            col("unique_user_agents") >= self.thresholds['user_agent_diversity']
        ).withColumn(
            # Detect IP rotation
            "ip_rotation",
            col("unique_ips") >= self.thresholds['ip_diversity']
        ).withColumn(
            # Detect automated timing patterns
            "automated_timing",
            (col("timing_variance") < self.thresholds['timing_variance']) & 
            (col("total_attempts") > 5)
        ).withColumn(
            # Detect no successful sessions
            "no_successful_sessions",
            col("successful_logins") == 0
        )
        
        return user_patterns
    
    def _analyze_ip_level_patterns(self, df: DataFrame) -> DataFrame:
        """Analyze credential stuffing patterns at IP address level."""
        self.logger.debug("Analyzing IP-level credential stuffing patterns")
        
        ip_patterns = df.groupBy("remote_addr").agg(
            # Volume metrics
            count("*").alias("total_attempts"),
            approx_count_distinct("user_id").alias("unique_users"),
            approx_count_distinct("organization_id").alias("unique_orgs"),
            approx_count_distinct("user_agent").alias("unique_user_agents"),
            
            # Success metrics
            spark_sum(when(col("result_code") == "0", 1).otherwise(0)).alias("successful_logins"),
            spark_sum(when(col("result_code") != "0", 1).otherwise(0)).alias("failed_attempts"),
            
            # Timing metrics
            (max("timestamp").cast("long") - min("timestamp").cast("long")).alias("activity_duration"),
            stddev(unix_timestamp("timestamp")).alias("timing_variance"),
            
            # Pattern metrics
            collect_list("user_agent").alias("user_agents_used"),
            collect_list("user_id").alias("users_targeted")
        ).withColumn(
            # Calculate failure rate
            "failure_rate",
            col("failed_attempts").cast(DoubleType()) / col("total_attempts").cast(DoubleType())
        ).withColumn(
            # Detect spray attacks (many users from single IP)
            "spray_attack_pattern",
            col("unique_users") >= 10  # 10+ different users
        ).withColumn(
            # Detect cross-org attacks
            "cross_org_attacks",
            col("unique_orgs") >= 3  # 3+ different organizations
        ).withColumn(
            # Detect user agent rotation
            "user_agent_rotation",
            col("unique_user_agents") >= self.thresholds['user_agent_diversity']
        ).withColumn(
            # High volume from single IP
            "high_volume_ip",
            col("total_attempts") >= 100  # 100+ attempts
        )
        
        return ip_patterns
    
    def _analyze_org_level_patterns(self, df: DataFrame) -> DataFrame:
        """Analyze credential stuffing patterns at organization level."""
        self.logger.debug("Analyzing organization-level credential stuffing patterns")
        
        org_patterns = df.groupBy("organization_id").agg(
            # Volume metrics
            count("*").alias("total_attempts"),
            approx_count_distinct("user_id").alias("unique_users"),
            approx_count_distinct("remote_addr").alias("unique_ips"),
            
            # Success metrics
            spark_sum(when(col("result_code") == "0", 1).otherwise(0)).alias("successful_logins"),
            spark_sum(when(col("result_code") != "0", 1).otherwise(0)).alias("failed_attempts"),
            
            # Geographic diversity
            approx_count_distinct("remote_addr").alias("ip_diversity")
        ).withColumn(
            # Calculate failure rate
            "org_failure_rate",
            col("failed_attempts").cast(DoubleType()) / col("total_attempts").cast(DoubleType())
        ).withColumn(
            # Detect organization under attack
            "org_under_attack",
            (col("org_failure_rate") > 0.7) & (col("total_attempts") > 50)
        ).withColumn(
            # Detect widespread targeting
            "widespread_targeting",
            col("unique_users") >= (col("total_attempts") * 0.8)  # High user diversity
        )
        
        return org_patterns
    
    def _combine_detection_signals(self, original_df: DataFrame, 
                                 user_signals: DataFrame,
                                 ip_signals: DataFrame, 
                                 org_signals: DataFrame) -> DataFrame:
        """Combine detection signals from different analysis levels."""
        self.logger.debug("Combining credential stuffing detection signals")
        
        # Join all signals back to original DataFrame
        combined_df = original_df.alias("orig") \
            .join(user_signals.alias("user"), "user_id", "left") \
            .join(ip_signals.alias("ip"), "remote_addr", "left") \
            .join(org_signals.alias("org"), "organization_id", "left")
        
        # Create comprehensive signal flags
        signal_df = combined_df.withColumn(
            # High failure rate signal
            "signal_high_failure_rate",
            (col("user.failure_rate") > self.thresholds['failure_rate']) |
            (col("ip.failure_rate") > self.thresholds['failure_rate'])
        ).withColumn(
            # Rapid attempts signal
            "signal_rapid_attempts",
            col("user.rapid_attempts") | col("ip.high_volume_ip")
        ).withColumn(
            # Infrastructure diversity signal
            "signal_infrastructure_diversity",
            col("user.multiple_user_agents") | col("user.ip_rotation") | col("ip.user_agent_rotation")
        ).withColumn(
            # Automated behavior signal
            "signal_automated_behavior",
            col("user.automated_timing") | 
            (col("ip.timing_variance") < self.thresholds['timing_variance'])
        ).withColumn(
            # Attack pattern signal
            "signal_attack_patterns",
            col("ip.spray_attack_pattern") | col("ip.cross_org_attacks") | col("org.org_under_attack")
        ).withColumn(
            # No success signal
            "signal_no_success",
            col("user.no_successful_sessions") & (col("user.total_attempts") > 5)
        )
        
        return signal_df
    
    def _calculate_credential_stuffing_scores(self, signal_df: DataFrame) -> DataFrame:
        """Calculate final credential stuffing detection scores."""
        self.logger.debug("Calculating credential stuffing detection scores")
        
        # Define signal weights
        signal_weights = {
            'signal_high_failure_rate': 0.25,
            'signal_rapid_attempts': 0.20,
            'signal_infrastructure_diversity': 0.15,
            'signal_automated_behavior': 0.15,
            'signal_attack_patterns': 0.15,
            'signal_no_success': 0.10
        }
        
        # Calculate weighted score
        from pyspark.sql.functions import lit
        score_expression = lit(0.0)
        for signal, weight in signal_weights.items():
            score_expression = score_expression + (
                when(col(signal), weight).otherwise(0.0)
            )
        
        result_df = signal_df.withColumn(
            "credential_stuffing_score", score_expression
        ).withColumn(
            # Count active signals
            "active_signals_count",
            sum([when(col(signal), 1).otherwise(0) for signal in signal_weights.keys()])
        ).withColumn(
            # Determine if credential stuffing detected
            "is_credential_stuffing",
            col("credential_stuffing_score") >= self.config.credential_stuffing_threshold
        ).withColumn(
            # Calculate confidence based on signal consistency
            "credential_stuffing_confidence",
            col("credential_stuffing_score")  # Simplified confidence = score
        ).withColumn(
            # Generate detection reasons
            "credential_stuffing_reasons",
            self._generate_detection_reasons_expression(signal_weights.keys())
        )
        
        return result_df
    
    def _generate_detection_reasons_expression(self, signal_columns: List[str]):
        """Generate SQL expression for detection reasons."""
        reason_mapping = {
            'signal_high_failure_rate': 'High login failure rate detected',
            'signal_rapid_attempts': 'Rapid login attempts observed',
            'signal_infrastructure_diversity': 'Multiple user agents/IPs used',
            'signal_automated_behavior': 'Automated timing patterns detected',
            'signal_attack_patterns': 'Attack patterns identified',
            'signal_no_success': 'No successful logins despite attempts'
        }
        
        reasons = []
        for signal in signal_columns:
            if signal in reason_mapping:
                reasons.append(
                    when(col(signal), lit(reason_mapping[signal])).otherwise(lit(None))
                )
        
        # Filter out null values and create array
        if reasons:
            return array(*reasons)
        else:
            return array(lit(None))
    
    def analyze_credential_stuffing_trends(self, df: DataFrame, 
                                         time_window: str = "1 hour") -> DataFrame:
        """
        Analyze credential stuffing trends over time.
        
        Args:
            df: DataFrame with credential stuffing detection results
            time_window: Time window for trend analysis
            
        Returns:
            DataFrame with trend analysis results
        """
        self.logger.info(f"Analyzing credential stuffing trends with {time_window} window")
        
        # Create time windows
        trend_df = df.filter(col("is_credential_stuffing") == True) \
            .withColumn("time_window", window(col("timestamp"), time_window)) \
            .groupBy("time_window") \
            .agg(
                count("*").alias("credential_stuffing_events"),
                approx_count_distinct("user_id").alias("affected_users"),
                approx_count_distinct("organization_id").alias("affected_orgs"),
                approx_count_distinct("remote_addr").alias("attack_ips"),
                mean("credential_stuffing_score").alias("avg_score"),
                max("credential_stuffing_score").alias("max_score")
            ) \
            .orderBy("time_window")
        
        return trend_df
    
    def get_top_attack_sources(self, df: DataFrame, limit: int = 10) -> DataFrame:
        """
        Get top sources of credential stuffing attacks.
        
        Args:
            df: DataFrame with credential stuffing detection results
            limit: Number of top sources to return
            
        Returns:
            DataFrame with top attack sources
        """
        attack_sources = df.filter(col("is_credential_stuffing") == True) \
            .groupBy("remote_addr") \
            .agg(
                count("*").alias("attack_attempts"),
                approx_count_distinct("user_id").alias("users_targeted"),
                approx_count_distinct("organization_id").alias("orgs_targeted"),
                mean("credential_stuffing_score").alias("avg_attack_score"),
                collect_list("user_agent").alias("user_agents_used")
            ) \
            .orderBy(desc("attack_attempts")) \
            .limit(limit)
        
        return attack_sources
    
    def generate_credential_stuffing_report(self, df: DataFrame) -> Dict:
        """
        Generate comprehensive credential stuffing detection report.
        
        Args:
            df: DataFrame with detection results
            
        Returns:
            Dictionary containing report data
        """
        self.logger.info("Generating credential stuffing detection report")
        
        # Basic statistics
        total_events = df.count()
        credential_stuffing_events = df.filter(col("is_credential_stuffing") == True).count()
        
        if total_events == 0:
            return {
                'summary': {
                    'total_events': 0,
                    'credential_stuffing_events': 0,
                    'detection_rate': 0.0
                },
                'message': 'No events to analyze'
            }
        
        detection_rate = credential_stuffing_events / total_events
        
        # Signal analysis
        signal_stats = df.select([
            spark_sum(when(col("signal_high_failure_rate"), 1).otherwise(0)).alias("high_failure_rate"),
            spark_sum(when(col("signal_rapid_attempts"), 1).otherwise(0)).alias("rapid_attempts"),
            spark_sum(when(col("signal_infrastructure_diversity"), 1).otherwise(0)).alias("infrastructure_diversity"),
            spark_sum(when(col("signal_automated_behavior"), 1).otherwise(0)).alias("automated_behavior"),
            spark_sum(when(col("signal_attack_patterns"), 1).otherwise(0)).alias("attack_patterns"),
            spark_sum(when(col("signal_no_success"), 1).otherwise(0)).alias("no_success")
        ]).collect()[0]
        
        # Score distribution
        score_stats = df.select(
            mean("credential_stuffing_score").alias("avg_score"),
            stddev("credential_stuffing_score").alias("score_stddev"),
            min("credential_stuffing_score").alias("min_score"),
            max("credential_stuffing_score").alias("max_score")
        ).collect()[0]
        
        # Top targets
        top_targeted_users = df.filter(col("is_credential_stuffing") == True) \
            .groupBy("user_id") \
            .count() \
            .orderBy(desc("count")) \
            .limit(5) \
            .collect()
        
        top_attack_ips = df.filter(col("is_credential_stuffing") == True) \
            .groupBy("remote_addr") \
            .count() \
            .orderBy(desc("count")) \
            .limit(5) \
            .collect()
        
        report = {
            'summary': {
                'total_events': total_events,
                'credential_stuffing_events': credential_stuffing_events,
                'detection_rate': detection_rate,
                'analysis_timestamp': datetime.utcnow().isoformat()
            },
            'signal_analysis': {
                'high_failure_rate': signal_stats['high_failure_rate'],
                'rapid_attempts': signal_stats['rapid_attempts'],
                'infrastructure_diversity': signal_stats['infrastructure_diversity'],
                'automated_behavior': signal_stats['automated_behavior'],
                'attack_patterns': signal_stats['attack_patterns'],
                'no_success': signal_stats['no_success']
            },
            'score_distribution': {
                'average_score': float(score_stats['avg_score'] or 0.0),
                'score_standard_deviation': float(score_stats['score_stddev'] or 0.0),
                'minimum_score': float(score_stats['min_score'] or 0.0),
                'maximum_score': float(score_stats['max_score'] or 0.0)
            },
            'top_targets': {
                'users': [{'user_id': row['user_id'], 'attacks': row['count']} 
                         for row in top_targeted_users],
                'attack_sources': [{'ip_address': row['remote_addr'], 'attempts': row['count']} 
                                 for row in top_attack_ips]
            },
            'recommendations': self._generate_mitigation_recommendations(
                detection_rate, signal_stats, credential_stuffing_events
            )
        }
        
        return report
    
    def _generate_mitigation_recommendations(self, detection_rate: float, 
                                          signal_stats: Dict, 
                                          attack_count: int) -> List[str]:
        """Generate mitigation recommendations based on detection results."""
        recommendations = []
        
        if detection_rate > 0.1:  # More than 10% credential stuffing
            recommendations.append("High credential stuffing activity detected - implement rate limiting")
        
        if signal_stats['high_failure_rate'] > attack_count * 0.8:
            recommendations.append("Implement account lockout policies for repeated failures")
        
        if signal_stats['rapid_attempts'] > attack_count * 0.5:
            recommendations.append("Deploy CAPTCHA or similar challenges for rapid attempts")
        
        if signal_stats['infrastructure_diversity'] > attack_count * 0.6:
            recommendations.append("Monitor and block suspicious user agent patterns")
        
        if signal_stats['automated_behavior'] > attack_count * 0.4:
            recommendations.append("Implement behavioral analysis to detect automation")
        
        if attack_count > 1000:
            recommendations.append("Consider implementing advanced bot detection solutions")
        
        if not recommendations:
            recommendations.append("Continue monitoring - current activity levels are manageable")
        
        return recommendations


# Utility functions
def calculate_timing_entropy(timestamps: List[datetime]) -> float:
    """Calculate entropy of timing intervals to detect automation."""
    if len(timestamps) < 2:
        return 0.0
    
    # Calculate intervals between consecutive timestamps
    intervals = []
    for i in range(1, len(timestamps)):
        interval = (timestamps[i] - timestamps[i-1]).total_seconds()
        intervals.append(interval)
    
    # Calculate entropy of intervals
    from collections import Counter
    import math
    
    if not intervals:
        return 0.0
    
    # Discretize intervals into buckets
    buckets = [int(interval) for interval in intervals]
    counter = Counter(buckets)
    
    # Calculate entropy
    total = len(buckets)
    entropy = 0.0
    
    for count in counter.values():
        probability = count / total
        if probability > 0:
            entropy -= probability * math.log2(probability)
    
    return entropy
