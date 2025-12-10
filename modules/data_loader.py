"""
Data Loader Module
Handles file uploads and data loading from various sources
"""

import pandas as pd
import streamlit as st
from typing import Optional, Tuple
import io


class DataLoader:
    """Handles data ingestion from multiple sources"""
    
    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.filename: str = ""
        self.load_status: dict = {}
    
    def load_from_upload(self, uploaded_file) -> Tuple[bool, str]:
        """
        Load data from Streamlit file uploader
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            self.filename = uploaded_file.name
            
            # Handle different file types
            if uploaded_file.name.endswith('.csv'):
                self.df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith(('.xls', '.xlsx')):
                self.df = pd.read_excel(uploaded_file)
            else:
                return False, "Unsupported file format. Please upload CSV or Excel files."
            
            # Basic validation
            if self.df.empty:
                return False, "The uploaded file is empty."
            
            if self.df.shape[0] < 2:
                return False, "Dataset must have at least 2 rows."
            
            self.load_status = {
                'rows': self.df.shape[0],
                'columns': self.df.shape[1],
                'memory_usage': f"{self.df.memory_usage(deep=True).sum() / 1024:.2f} KB"
            }
            
            return True, f"Successfully loaded {self.filename}"
            
        except Exception as e:
            return False, f"Error loading file: {str(e)}"
    
    def load_from_url(self, url: str) -> Tuple[bool, str]:
        """
        Load data from a URL
        
        Args:
            url: URL to CSV file
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            self.df = pd.read_csv(url)
            self.filename = url.split('/')[-1]
            
            if self.df.empty:
                return False, "The dataset from URL is empty."
            
            self.load_status = {
                'rows': self.df.shape[0],
                'columns': self.df.shape[1],
                'memory_usage': f"{self.df.memory_usage(deep=True).sum() / 1024:.2f} KB"
            }
            
            return True, f"Successfully loaded data from URL"
            
        except Exception as e:
            return False, f"Error loading from URL: {str(e)}"
    
    def get_dataframe(self) -> Optional[pd.DataFrame]:
        """Return the loaded dataframe"""
        return self.df
    
    def get_basic_info(self) -> dict:
        """Get basic information about the loaded dataset"""
        if self.df is None:
            return {}
        
        return {
            'filename': self.filename,
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'load_status': self.load_status
        }
    
    def preview_data(self, n_rows: int = 5) -> pd.DataFrame:
        """Return first n rows for preview"""
        if self.df is None:
            return pd.DataFrame()
        return self.df.head(n_rows)