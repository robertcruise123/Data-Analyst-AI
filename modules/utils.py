"""
Utils Module
Helper functions for the Data Preprocessor Agent
"""

import pandas as pd
import numpy as np
from typing import Dict, List


def format_bytes(bytes_size: int) -> str:
    """
    Convert bytes to human-readable format
    
    Args:
        bytes_size: Size in bytes
        
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} TB"


def get_column_summary(df: pd.DataFrame, column: str) -> Dict:
    """
    Get a comprehensive summary of a single column
    
    Args:
        df: DataFrame
        column: Column name
        
    Returns:
        Dictionary with column summary
    """
    summary = {
        'name': column,
        'dtype': str(df[column].dtype),
        'count': int(df[column].count()),
        'missing': int(df[column].isnull().sum()),
        'unique': int(df[column].nunique())
    }
    
    if pd.api.types.is_numeric_dtype(df[column]):
        summary.update({
            'mean': float(df[column].mean()) if not df[column].isnull().all() else None,
            'std': float(df[column].std()) if not df[column].isnull().all() else None,
            'min': float(df[column].min()) if not df[column].isnull().all() else None,
            'max': float(df[column].max()) if not df[column].isnull().all() else None
        })
    
    return summary


def detect_date_columns(df: pd.DataFrame) -> List[str]:
    """
    Detect potential date columns in the dataframe
    
    Args:
        df: DataFrame
        
    Returns:
        List of column names that might be dates
    """
    potential_dates = []
    
    for col in df.columns:
        # Check if column name suggests it's a date
        if any(word in col.lower() for word in ['date', 'time', 'year', 'month', 'day']):
            potential_dates.append(col)
            continue
        
        # Try to parse as datetime
        try:
            pd.to_datetime(df[col], errors='raise')
            potential_dates.append(col)
        except:
            pass
    
    return potential_dates


def calculate_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate correlation matrix for numeric columns
    
    Args:
        df: DataFrame
        
    Returns:
        Correlation matrix
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        return df[numeric_cols].corr()
    return pd.DataFrame()


def suggest_column_drops(df: pd.DataFrame, threshold: float = 0.95) -> List[str]:
    """
    Suggest columns to drop based on correlation and missing values
    
    Args:
        df: DataFrame
        threshold: Correlation threshold for suggesting drops
        
    Returns:
        List of column names suggested for dropping
    """
    suggestions = []
    
    # Suggest dropping columns with too many missing values
    for col in df.columns:
        missing_pct = (df[col].isnull().sum() / len(df)) * 100
        if missing_pct > 90:
            suggestions.append(col)
    
    # Suggest dropping highly correlated columns
    corr_matrix = calculate_correlation_matrix(df)
    if not corr_matrix.empty:
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > threshold:
                    col_name = corr_matrix.columns[j]
                    if col_name not in suggestions:
                        suggestions.append(col_name)
    
    return suggestions


def generate_markdown_report(cleaning_log: List[Dict], df_original: pd.DataFrame, df_cleaned: pd.DataFrame) -> str:
    """
    Generate a markdown report of cleaning operations
    
    Args:
        cleaning_log: List of cleaning actions
        df_original: Original dataframe
        df_cleaned: Cleaned dataframe
        
    Returns:
        Markdown formatted report
    """
    report = "# Data Cleaning Report\n\n"
    report += f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    
    report += "## Summary\n\n"
    report += f"- **Original Shape:** {df_original.shape[0]} rows × {df_original.shape[1]} columns\n"
    report += f"- **Cleaned Shape:** {df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns\n"
    report += f"- **Rows Removed:** {df_original.shape[0] - df_cleaned.shape[0]}\n"
    report += f"- **Columns Removed:** {df_original.shape[1] - df_cleaned.shape[1]}\n"
    report += f"- **Total Actions:** {len(cleaning_log)}\n\n"
    
    if cleaning_log:
        report += "## Cleaning Actions\n\n"
        for i, action in enumerate(cleaning_log, 1):
            report += f"### {i}. {action['action'].replace('_', ' ').title()}\n"
            report += f"- **Column:** {action['column']}\n"
            report += f"- **Timestamp:** {action['timestamp']}\n"
            if action['details']:
                report += "- **Details:**\n"
                for key, value in action['details'].items():
                    report += f"  - {key}: {value}\n"
            report += "\n"
    
    return report