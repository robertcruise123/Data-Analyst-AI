"""
Data Cleaner Module
Intelligent cleaning operations with logging
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class DataCleaner:
    """Handles automated and user-guided data cleaning"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()  # Work on a copy
        self.original_df = df.copy()  # Keep original for comparison
        self.cleaning_log = []  # Track all actions
    
    def log_action(self, action: str, column: str = None, details: dict = None):
        """Log cleaning actions for audit trail"""
        log_entry = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'action': action,
            'column': column,
            'details': details or {}
        }
        self.cleaning_log.append(log_entry)
    
    def handle_missing_values(
        self, 
        column: str, 
        strategy: str, 
        drop_column: bool = False
    ) -> Tuple[bool, str]:
        """
        Handle missing values in a specific column
        
        Args:
            column: Column name
            strategy: 'mean', 'median', 'mode', 'ffill', 'bfill', or 'drop'
            drop_column: If True, drop the entire column
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            if column not in self.df.columns:
                return False, f"Column '{column}' not found"
            
            missing_before = self.df[column].isnull().sum()
            
            if drop_column:
                self.df = self.df.drop(columns=[column])
                self.log_action(
                    'drop_column',
                    column,
                    {'reason': 'user_requested', 'missing_count': int(missing_before)}
                )
                return True, f"Column '{column}' dropped successfully"
            
            # Apply imputation strategy
            if strategy == 'mean':
                if not pd.api.types.is_numeric_dtype(self.df[column]):
                    return False, f"Cannot use mean for non-numeric column '{column}'. Try 'mode' instead."
                fill_value = self.df[column].mean()
                self.df[column].fillna(fill_value, inplace=True)
                
            elif strategy == 'median':
                if not pd.api.types.is_numeric_dtype(self.df[column]):
                    return False, f"Cannot use median for non-numeric column '{column}'. Try 'mode' instead."
                fill_value = self.df[column].median()
                self.df[column].fillna(fill_value, inplace=True)
                
            elif strategy == 'mode':
                fill_value = self.df[column].mode()
                if len(fill_value) > 0:
                    self.df[column].fillna(fill_value[0], inplace=True)
                else:
                    return False, f"No mode found for column '{column}'"
                    
            elif strategy == 'ffill':
                self.df[column].fillna(method='ffill', inplace=True)
                fill_value = 'forward_fill'
                
            elif strategy == 'bfill':
                self.df[column].fillna(method='bfill', inplace=True)
                fill_value = 'backward_fill'
                
            elif strategy == 'drop':
                self.df = self.df.dropna(subset=[column])
                self.log_action(
                    'drop_rows',
                    column,
                    {'missing_count': int(missing_before)}
                )
                return True, f"Dropped {missing_before} rows with missing values in '{column}'"
            
            else:
                return False, f"Unknown strategy: {strategy}"
            
            missing_after = self.df[column].isnull().sum()
            
            self.log_action(
                'impute_missing',
                column,
                {
                    'strategy': strategy,
                    'fill_value': str(fill_value) if not isinstance(fill_value, str) else fill_value,
                    'missing_before': int(missing_before),
                    'missing_after': int(missing_after)
                }
            )
            
            return True, f"Applied {strategy} imputation to '{column}'"
            
        except Exception as e:
            return False, f"Error handling missing values: {str(e)}"
    
    def suggest_imputation_strategy(self, column: str, missing_pct: float) -> str:
        """
        Suggest the best imputation strategy based on column type and missing percentage
        
        Args:
            column: Column name
            missing_pct: Percentage of missing values
            
        Returns:
            Suggested strategy
        """
        # Check if column still exists in dataframe
        if column not in self.df.columns:
            return 'drop_column'
        
        if missing_pct > 50:
            return 'drop_column'
        
        if pd.api.types.is_numeric_dtype(self.df[column]):
            # For numeric columns, check skewness
            skewness = abs(self.df[column].skew())
            if skewness > 1:
                return 'median'  # Use median for skewed data
            else:
                return 'mean'
        else:
            # For categorical columns, use mode
            return 'mode'
    
    def remove_duplicates(self, subset: Optional[List[str]] = None) -> Tuple[bool, str]:
        """
        Remove duplicate rows
        
        Args:
            subset: List of columns to consider for duplicates
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            before_count = len(self.df)
            self.df = self.df.drop_duplicates(subset=subset, keep='first')
            after_count = len(self.df)
            removed = before_count - after_count
            
            if removed > 0:
                self.log_action(
                    'remove_duplicates',
                    details={
                        'rows_removed': removed,
                        'subset': subset or 'all_columns'
                    }
                )
                return True, f"Removed {removed} duplicate rows"
            else:
                return True, "No duplicate rows found"
                
        except Exception as e:
            return False, f"Error removing duplicates: {str(e)}"
    
    def handle_outliers(
        self, 
        column: str, 
        method: str = 'clip', 
        threshold: float = 1.5
    ) -> Tuple[bool, str]:
        """
        Handle outliers in numeric columns
        
        Args:
            column: Column name
            method: 'clip' (cap at bounds) or 'remove' (drop rows)
            threshold: IQR multiplier (default 1.5)
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            if not pd.api.types.is_numeric_dtype(self.df[column]):
                return False, f"Column '{column}' is not numeric"
            
            Q1 = self.df[column].quantile(0.25)
            Q3 = self.df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outliers_before = ((self.df[column] < lower_bound) | 
                              (self.df[column] > upper_bound)).sum()
            
            if method == 'clip':
                self.df[column] = self.df[column].clip(lower=lower_bound, upper=upper_bound)
                action = 'clip_outliers'
            elif method == 'remove':
                self.df = self.df[
                    (self.df[column] >= lower_bound) & 
                    (self.df[column] <= upper_bound)
                ]
                action = 'remove_outliers'
            else:
                return False, f"Unknown method: {method}"
            
            self.log_action(
                action,
                column,
                {
                    'method': method,
                    'outliers_affected': int(outliers_before),
                    'lower_bound': round(lower_bound, 2),
                    'upper_bound': round(upper_bound, 2)
                }
            )
            
            return True, f"Handled {outliers_before} outliers in '{column}' using {method}"
            
        except Exception as e:
            return False, f"Error handling outliers: {str(e)}"
    
    def get_cleaned_dataframe(self) -> pd.DataFrame:
        """Return the cleaned dataframe"""
        return self.df
    
    def get_cleaning_report(self) -> Dict:
        """
        Generate a report of all cleaning actions
        
        Returns:
            Dictionary with cleaning summary
        """
        return {
            'total_actions': len(self.cleaning_log),
            'actions': self.cleaning_log,
            'original_shape': self.original_df.shape,
            'cleaned_shape': self.df.shape,
            'rows_changed': self.original_df.shape[0] - self.df.shape[0],
            'columns_changed': self.original_df.shape[1] - self.df.shape[1]
        }
    
    def reset_to_original(self):
        """Reset dataframe to original state"""
        self.df = self.original_df.copy()
        self.cleaning_log = []