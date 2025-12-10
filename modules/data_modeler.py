"""
Data Modeler Module
Handles model training, evaluation, and predictions
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, confusion_matrix
)

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# Regression Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR


class DataModeler:
    """Handles automatic model selection, training, and evaluation"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.problem_type = None
        self.target_column = None
        self.feature_columns = None
        self.models = {}
        self.results = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.label_encoders = {}
    
    def suggest_target_column(self) -> Dict[str, any]:
        """
        Intelligently suggest the best target column based on data characteristics
        
        Returns:
            Dictionary with 'suggested_column', 'reason', and 'confidence'
        """
        suggestions = []
        
        for col in self.df.columns:
            score = 0
            reasons = []
            
            # Skip if column is mostly null
            null_pct = (self.df[col].isnull().sum() / len(self.df)) * 100
            if null_pct > 50:
                continue
            
            col_lower = col.lower()
            
            # 1. Check column name patterns (high confidence indicators)
            target_keywords = ['target', 'label', 'class', 'outcome', 'result', 'prediction', 
                             'status', 'category', 'type', 'rating', 'score', 'price', 
                             'amount', 'value', 'churn', 'fraud', 'default', 'diagnosis']
            
            for keyword in target_keywords:
                if keyword in col_lower:
                    score += 30
                    reasons.append(f"Column name contains '{keyword}'")
                    break
            
            # 2. Check if it's at the end (common practice)
            if col == self.df.columns[-1]:
                score += 10
                reasons.append("Located at end of dataset (common convention)")
            
            # 3. Analyze data characteristics
            unique_count = self.df[col].nunique()
            total_count = len(self.df[col].dropna())
            unique_ratio = unique_count / total_count if total_count > 0 else 0
            
            # Good target: Not too many unique values (not an ID)
            if unique_count < total_count * 0.9:  # Not an identifier
                score += 15
                reasons.append(f"Has reasonable number of unique values ({unique_count})")
            
            # 4. Check for classification-like patterns
            if pd.api.types.is_numeric_dtype(self.df[col]):
                if unique_count < 20:  # Likely categorical
                    score += 15
                    reasons.append(f"Numeric with few categories ({unique_count}) - good for classification")
                elif unique_ratio > 0.1:  # Continuous but varied
                    score += 10
                    reasons.append("Continuous numeric - good for regression")
            else:
                # Categorical column
                if 2 <= unique_count <= 50:  # Good range for classification
                    score += 20
                    reasons.append(f"Categorical with {unique_count} classes - ideal for classification")
            
            # 5. Check if column has balanced distribution (not heavily skewed)
            if pd.api.types.is_numeric_dtype(self.df[col]):
                skewness = abs(self.df[col].skew())
                if skewness < 2:
                    score += 5
                    reasons.append("Well-distributed values")
            else:
                # For categorical, check balance
                value_counts = self.df[col].value_counts()
                if len(value_counts) > 1:
                    balance_ratio = value_counts.min() / value_counts.max()
                    if balance_ratio > 0.1:  # Not too imbalanced
                        score += 5
                        reasons.append("Reasonably balanced classes")
            
            # 6. Penalize if column name suggests it's a feature
            feature_indicators = ['id', 'index', 'key', 'date', 'time', 'name', 'description', 
                                'text', 'comment', 'url', 'link', 'address']
            for indicator in feature_indicators:
                if indicator in col_lower:
                    score -= 20
                    reasons.append(f"Likely a feature, not target (contains '{indicator}')")
                    break
            
            if score > 0:
                suggestions.append({
                    'column': col,
                    'score': score,
                    'reasons': reasons,
                    'unique_values': unique_count,
                    'data_type': str(self.df[col].dtype)
                })
        
        # Sort by score
        suggestions.sort(key=lambda x: x['score'], reverse=True)
        
        if suggestions:
            best = suggestions[0]
            confidence = min(100, (best['score'] / 100) * 100)  # Convert to percentage
            
            return {
                'suggested_column': best['column'],
                'confidence': confidence,
                'reasons': best['reasons'],
                'unique_values': best['unique_values'],
                'data_type': best['data_type'],
                'all_suggestions': suggestions[:3]  # Top 3
            }
        
        return {
            'suggested_column': None,
            'confidence': 0,
            'reasons': ['No clear target column detected'],
            'all_suggestions': []
        }
        
    def detect_problem_type(self, target_column: str) -> str:
        """
        Automatically detect if it's a classification or regression problem
        
        Args:
            target_column: Name of the target column
            
        Returns:
            'classification' or 'regression'
        """
        if target_column not in self.df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataframe")
        
        target_data = self.df[target_column].dropna()
        
        # Check if target is numeric
        if pd.api.types.is_numeric_dtype(target_data):
            unique_count = target_data.nunique()
            total_count = len(target_data)
            
            # If unique values are less than 5% of total or less than 20, it's likely classification
            if unique_count < 20 or (unique_count / total_count) < 0.05:
                return 'classification'
            else:
                return 'regression'
        else:
            # Non-numeric target means classification
            return 'classification'
    
    def prepare_data(
        self, 
        target_column: str, 
        test_size: float = 0.2,
        drop_columns: Optional[List[str]] = None
    ) -> Tuple[bool, str]:
        """
        Prepare data for modeling
        
        Args:
            target_column: Target variable column name
            test_size: Proportion of data for testing (0.1 to 0.5)
            drop_columns: List of columns to exclude from features
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            # CHECK FOR MISSING VALUES FIRST - Don't proceed if data isn't clean
            missing_count = self.df.isnull().sum().sum()
            if missing_count > 0:
                missing_cols = self.df.columns[self.df.isnull().any()].tolist()
                return False, f"Data contains missing values in {len(missing_cols)} column(s): {', '.join(missing_cols[:5])}{'...' if len(missing_cols) > 5 else ''}. Please clean the data in the Cleaning tab first."
            
            self.target_column = target_column
            self.problem_type = self.detect_problem_type(target_column)
            
            # Drop rows with missing target
            df_clean = self.df.dropna(subset=[target_column])
            
            # Separate features and target
            y = df_clean[target_column]
            X = df_clean.drop(columns=[target_column])
            
            # Drop specified columns
            if drop_columns:
                X = X.drop(columns=[col for col in drop_columns if col in X.columns])
            
            # Handle categorical features
            categorical_cols = X.select_dtypes(include=['object', 'category']).columns
            
            for col in categorical_cols:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            
            # Encode target if classification
            if self.problem_type == 'classification' and not pd.api.types.is_numeric_dtype(y):
                le = LabelEncoder()
                y = le.fit_transform(y.astype(str))
                self.label_encoders['target'] = le
            
            # Store feature columns
            self.feature_columns = list(X.columns)
            
            # Split data
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Scale features
            self.scaler = StandardScaler()
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)
            
            return True, f"Data prepared successfully. Problem type: {self.problem_type}"
            
        except Exception as e:
            return False, f"Error preparing data: {str(e)}"
    
    def get_available_models(self) -> Dict[str, List[str]]:
        """
        Get list of available models based on problem type
        
        Returns:
            Dictionary with classification and regression models
        """
        classification_models = [
            'Logistic Regression',
            'Decision Tree',
            'Random Forest',
            'Gradient Boosting',
            'Support Vector Machine',
            'Naive Bayes',
            'K-Nearest Neighbors'
        ]
        
        regression_models = [
            'Linear Regression',
            'Ridge Regression',
            'Lasso Regression',
            'Decision Tree',
            'Random Forest',
            'Gradient Boosting',
            'Support Vector Machine'
        ]
        
        return {
            'classification': classification_models,
            'regression': regression_models
        }
    
    def suggest_models(self) -> List[str]:
        """
        Suggest best models based on problem type and data characteristics
        
        Returns:
            List of recommended model names
        """
        if self.problem_type == 'classification':
            n_samples = len(self.y_train)
            n_features = self.X_train.shape[1]
            n_classes = len(np.unique(self.y_train))
            
            if n_samples < 1000:
                return ['Logistic Regression', 'Decision Tree', 'Naive Bayes']
            elif n_features > 50:
                return ['Random Forest', 'Gradient Boosting', 'Logistic Regression']
            else:
                return ['Random Forest', 'Gradient Boosting', 'Support Vector Machine']
        
        else:  # regression
            n_samples = len(self.y_train)
            n_features = self.X_train.shape[1]
            
            if n_samples < 1000:
                return ['Linear Regression', 'Ridge Regression', 'Decision Tree']
            elif n_features > 50:
                return ['Random Forest', 'Gradient Boosting', 'Ridge Regression']
            else:
                return ['Random Forest', 'Gradient Boosting', 'Support Vector Machine']
    
    def train_model(self, model_name: str) -> Tuple[bool, str, Dict]:
        """
        Train a specific model
        
        Args:
            model_name: Name of the model to train
            
        Returns:
            Tuple of (success: bool, message: str, metrics: dict)
        """
        try:
            if self.X_train is None:
                return False, "Please prepare data first", {}
            
            # Initialize model
            if self.problem_type == 'classification':
                models_map = {
                    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
                    'Decision Tree': DecisionTreeClassifier(random_state=42),
                    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
                    'Support Vector Machine': SVC(random_state=42),
                    'Naive Bayes': GaussianNB(),
                    'K-Nearest Neighbors': KNeighborsClassifier()
                }
            else:
                models_map = {
                    'Linear Regression': LinearRegression(),
                    'Ridge Regression': Ridge(random_state=42),
                    'Lasso Regression': Lasso(random_state=42),
                    'Decision Tree': DecisionTreeRegressor(random_state=42),
                    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
                    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
                    'Support Vector Machine': SVR()
                }
            
            if model_name not in models_map:
                return False, f"Model '{model_name}' not found", {}
            
            model = models_map[model_name]
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred_train = model.predict(self.X_train)
            y_pred_test = model.predict(self.X_test)
            
            # Calculate metrics
            if self.problem_type == 'classification':
                metrics = {
                    'train_accuracy': accuracy_score(self.y_train, y_pred_train),
                    'test_accuracy': accuracy_score(self.y_test, y_pred_test),
                    'precision': precision_score(self.y_test, y_pred_test, average='weighted', zero_division=0),
                    'recall': recall_score(self.y_test, y_pred_test, average='weighted', zero_division=0),
                    'f1_score': f1_score(self.y_test, y_pred_test, average='weighted', zero_division=0),
                    'confusion_matrix': confusion_matrix(self.y_test, y_pred_test).tolist()
                }
            else:
                metrics = {
                    'train_r2': r2_score(self.y_train, y_pred_train),
                    'test_r2': r2_score(self.y_test, y_pred_test),
                    'mse': mean_squared_error(self.y_test, y_pred_test),
                    'rmse': np.sqrt(mean_squared_error(self.y_test, y_pred_test)),
                    'mae': mean_absolute_error(self.y_test, y_pred_test)
                }
            
            # Store model and results
            self.models[model_name] = model
            self.results[model_name] = metrics
            
            return True, f"{model_name} trained successfully", metrics
            
        except Exception as e:
            return False, f"Error training model: {str(e)}", {}
    
    def get_feature_importance(self, model_name: str, top_n: int = 10) -> Optional[pd.DataFrame]:
        """
        Get feature importance for tree-based models
        
        Args:
            model_name: Name of the trained model
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance or None
        """
        if model_name not in self.models:
            return None
        
        model = self.models[model_name]
        
        # Check if model has feature_importances_
        if not hasattr(model, 'feature_importances_'):
            return None
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_columns,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).head(top_n)
        
        return importance_df
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compare all trained models
        
        Returns:
            DataFrame with model comparison
        """
        if not self.results:
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, metrics in self.results.items():
            row = {'Model': model_name}
            row.update(metrics)
            # Remove confusion_matrix from comparison table
            if 'confusion_matrix' in row:
                del row['confusion_matrix']
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def get_data_split_info(self) -> Dict:
        """
        Get information about data split
        
        Returns:
            Dictionary with split information
        """
        if self.X_train is None:
            return {}
        
        return {
            'total_samples': len(self.df),
            'train_samples': len(self.X_train),
            'test_samples': len(self.X_test),
            'train_percentage': (len(self.X_train) / (len(self.X_train) + len(self.X_test))) * 100,
            'test_percentage': (len(self.X_test) / (len(self.X_train) + len(self.X_test))) * 100,
            'n_features': self.X_train.shape[1],
            'feature_names': self.feature_columns
        }