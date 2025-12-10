"""
Data Analyzer Module
Detects missing values, anomalies, and data quality issues
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from scipy import stats


class DataAnalyzer:
    """Analyzes data quality and identifies issues"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.analysis_report = {}
    
    def analyze_missing_values(self) -> Dict:
        """
        Analyze missing values in the dataset
        
        Returns:
            Dictionary with missing value analysis
        """
        missing_info = {}
        
        for col in self.df.columns:
            missing_count = self.df[col].isnull().sum()
            missing_pct = (missing_count / len(self.df)) * 100
            
            if missing_count > 0:
                missing_info[col] = {
                    'count': int(missing_count),
                    'percentage': round(missing_pct, 2),
                    'action_required': missing_pct > 50  # Flag if >50% missing
                }
        
        return missing_info
    
    def detect_data_types(self) -> Dict:
        """
        Infer true data types (numeric, categorical, datetime)
        
        Returns:
            Dictionary with inferred data types
        """
        type_info = {}
        
        for col in self.df.columns:
            col_data = self.df[col].dropna()
            
            if len(col_data) == 0:
                type_info[col] = 'empty'
                continue
            
            # Check if datetime
            if pd.api.types.is_datetime64_any_dtype(col_data):
                type_info[col] = 'datetime'
            # Check if numeric
            elif pd.api.types.is_numeric_dtype(col_data):
                # Distinguish between ID-like and true numeric features
                unique_ratio = col_data.nunique() / len(col_data)
                if unique_ratio > 0.95 and col_data.nunique() == len(col_data):
                    type_info[col] = 'identifier'  # Likely an ID column
                else:
                    type_info[col] = 'numeric'
            # Check if categorical
            else:
                unique_count = col_data.nunique()
                if unique_count < 20:
                    type_info[col] = 'categorical_low'  # Few categories
                elif unique_count < 100:
                    type_info[col] = 'categorical_medium'
                else:
                    type_info[col] = 'categorical_high'  # High cardinality
        
        return type_info
    
    def detect_outliers(self, method: str = 'iqr') -> Dict:
        """
        Detect outliers in numeric columns
        
        Args:
            method: 'iqr' or 'zscore'
            
        Returns:
            Dictionary with outlier information
        """
        outlier_info = {}
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_data = self.df[col].dropna()
            
            if len(col_data) == 0:
                continue
            
            if method == 'iqr':
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]
                
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(col_data))
                outliers = col_data[z_scores > 3]
            
            if len(outliers) > 0:
                outlier_info[col] = {
                    'count': len(outliers),
                    'percentage': round((len(outliers) / len(col_data)) * 100, 2),
                    'method': method
                }
        
        return outlier_info
    
    def get_column_statistics(self) -> Dict:
        """
        Get basic statistics for all columns
        
        Returns:
            Dictionary with column statistics
        """
        stats_info = {}
        
        for col in self.df.columns:
            col_stats = {
                'unique_count': int(self.df[col].nunique()),
                'null_count': int(self.df[col].isnull().sum()),
                'dtype': str(self.df[col].dtype)
            }
            
            # Add numeric statistics
            if pd.api.types.is_numeric_dtype(self.df[col]):
                col_stats.update({
                    'mean': round(self.df[col].mean(), 2) if not self.df[col].isnull().all() else None,
                    'median': round(self.df[col].median(), 2) if not self.df[col].isnull().all() else None,
                    'std': round(self.df[col].std(), 2) if not self.df[col].isnull().all() else None,
                    'min': round(self.df[col].min(), 2) if not self.df[col].isnull().all() else None,
                    'max': round(self.df[col].max(), 2) if not self.df[col].isnull().all() else None
                })
            
            # Add categorical statistics
            else:
                most_common = self.df[col].mode()
                col_stats['most_common'] = most_common[0] if len(most_common) > 0 else None
            
            stats_info[col] = col_stats
        
        return stats_info
    
    def generate_full_report(self) -> Dict:
        """
        Generate a comprehensive data quality report
        
        Returns:
            Complete analysis report
        """
        self.analysis_report = {
            'missing_values': self.analyze_missing_values(),
            'data_types': self.detect_data_types(),
            'outliers': self.detect_outliers(),
            'statistics': self.get_column_statistics(),
            'shape': {
                'rows': self.df.shape[0],
                'columns': self.df.shape[1]
            }
        }
        
        return self.analysis_report
    
    def get_critical_issues(self) -> List[str]:
        """
        Get list of critical issues that require user attention
        
        Returns:
            List of issue descriptions
        """
        issues = []
        
        # Check missing values
        missing = self.analyze_missing_values()
        for col, info in missing.items():
            if info['action_required']:
                issues.append(f"⚠️ Column '{col}' has {info['percentage']}% missing values (>50%)")
        
        # Check for completely empty columns
        for col in self.df.columns:
            if self.df[col].isnull().all():
                issues.append(f"❌ Column '{col}' is completely empty")
        
        return issues