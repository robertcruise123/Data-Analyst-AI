"""
Results Page - Dedicated page for showing model training results
Run after training completes
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Add modules directory to path
modules_path = str(Path(__file__).parent / 'modules')
if modules_path not in sys.path:
    sys.path.insert(0, modules_path)

from data_modeler import DataModeler

# Page configuration
st.set_page_config(
    page_title="Training Results",
    page_icon="📊",
    layout="wide"
)

# Check if we have results
if 'data_modeler' not in st.session_state or not st.session_state.data_modeler:
    st.error("❌ No training results found!")
    st.info("Please train models first from the main app.")
    if st.button("← Back to Main App"):
        st.switch_page("app.py")
    st.stop()

modeler = st.session_state.data_modeler

if not modeler.results:
    st.error("❌ No trained models found!")
    if st.button("← Back to Main App"):
        st.switch_page("app.py")
    st.stop()

# === HEADER ===
st.title("🎉 Training Complete!")
st.markdown("---")

# === QUICK SUMMARY ===
col1, col2, col3, col4 = st.columns(4)

col1.metric("Models Trained", len(modeler.results))
col2.metric("Problem Type", modeler.problem_type.title())
col3.metric("Target Column", modeler.target_column)

split_info = modeler.get_data_split_info()
col4.metric("Features Used", split_info['n_features'])

# === BEST MODEL SECTION ===
st.markdown("---")
st.header("🏆 Best Performing Model")

comparison_df = modeler.compare_models()

if modeler.problem_type == 'classification':
    primary_metric = 'test_accuracy'
    metric_name = 'Test Accuracy'
else:
    primary_metric = 'test_r2'
    metric_name = 'Test R²'

best_idx = comparison_df[primary_metric].idxmax()
best_model = comparison_df.loc[best_idx, 'Model']
best_score = comparison_df.loc[best_idx, primary_metric]

col1, col2 = st.columns([1, 2])

with col1:
    st.success(f"### {best_model}")
    st.metric(metric_name, f"{best_score:.4f}", delta="Best")
    
    st.markdown("**Model Details:**")
    st.write(f"- Problem: {modeler.problem_type.title()}")
    st.write(f"- Target: {modeler.target_column}")
    st.write(f"- Training samples: {split_info['train_samples']}")
    st.write(f"- Test samples: {split_info['test_samples']}")

with col2:
    st.markdown("### 📊 All Models Comparison")
    chart_data = comparison_df.set_index('Model')[primary_metric]
    st.bar_chart(chart_data, height=300)

# === DETAILED METRICS ===
st.markdown("---")
st.header("📈 Detailed Performance Metrics")

# Show all metrics in table
st.dataframe(comparison_df.round(4), use_container_width=True, height=200)

# Individual model details
st.markdown("### 🔍 Individual Model Reports")

for model_name in modeler.results.keys():
    with st.expander(f"📊 {model_name}"):
        metrics = modeler.results[model_name]
        
        if modeler.problem_type == 'classification':
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Test Accuracy", f"{metrics['test_accuracy']:.4f}")
            col2.metric("Precision", f"{metrics['precision']:.4f}")
            col3.metric("Recall", f"{metrics['recall']:.4f}")
            col4.metric("F1 Score", f"{metrics['f1_score']:.4f}")
            
            st.markdown("**Training vs Testing:**")
            col1, col2 = st.columns(2)
            col1.metric("Train Accuracy", f"{metrics['train_accuracy']:.4f}")
            col2.metric("Test Accuracy", f"{metrics['test_accuracy']:.4f}")
            
            overfitting = metrics['train_accuracy'] - metrics['test_accuracy']
            if overfitting > 0.1:
                st.warning(f"⚠️ Possible overfitting detected (difference: {overfitting:.4f})")
            
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("R² Score", f"{metrics['test_r2']:.4f}")
            col2.metric("RMSE", f"{metrics['rmse']:.4f}")
            col3.metric("MAE", f"{metrics['mae']:.4f}")
            
            st.markdown("**Training vs Testing:**")
            col1, col2 = st.columns(2)
            col1.metric("Train R²", f"{metrics['train_r2']:.4f}")
            col2.metric("Test R²", f"{metrics['test_r2']:.4f}")
            
            overfitting = metrics['train_r2'] - metrics['test_r2']
            if overfitting > 0.1:
                st.warning(f"⚠️ Possible overfitting detected (difference: {overfitting:.4f})")

# === FEATURE IMPORTANCE ===
st.markdown("---")
st.header("🎯 Feature Importance")

feature_imp = modeler.get_feature_importance(best_model)

if feature_imp is not None:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(f"**Top 10 Features for {best_model}**")
        st.dataframe(feature_imp, use_container_width=True, height=400)
    
    with col2:
        st.markdown("**Visual Representation**")
        chart_data = feature_imp.set_index('Feature')['Importance']
        st.bar_chart(chart_data, height=400)
else:
    st.info(f"Feature importance not available for {best_model}")

# === DOWNLOAD SECTION ===
st.markdown("---")
st.header("📥 Download Results")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Cleaned Dataset**")
    if 'df' in st.session_state and st.session_state.df is not None:
        csv = st.session_state.df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="cleaned_data.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary"
        )

with col2:
    st.markdown("**Model Results**")
    results_csv = comparison_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results CSV",
        data=results_csv,
        file_name="model_results.csv",
        mime="text/csv",
        use_container_width=True,
        type="primary"
    )

with col3:
    st.markdown("**Full Report**")
    
    # Generate comprehensive markdown report
    report_md = f"""# Machine Learning Training Report

**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Summary
- **Problem Type:** {modeler.problem_type.title()}
- **Target Column:** {modeler.target_column}
- **Models Trained:** {len(modeler.results)}
- **Best Model:** {best_model}
- **Best Score:** {best_score:.4f}

## Dataset Information
- **Training Samples:** {split_info['train_samples']}
- **Testing Samples:** {split_info['test_samples']}
- **Features Used:** {split_info['n_features']}

## Model Performance

{comparison_df.to_markdown(index=False)}

## Best Model: {best_model}
- **{metric_name}:** {best_score:.4f}

## Feature Importance
"""
    
    if feature_imp is not None:
        report_md += f"\nTop 10 features for {best_model}:\n\n"
        report_md += feature_imp.to_markdown(index=False)
    else:
        report_md += f"\nFeature importance not available for {best_model}\n"
    
    st.download_button(
        label="📥 Download Full Report",
        data=report_md,
        file_name="training_report.md",
        mime="text/markdown",
        use_container_width=True,
        type="primary"
    )

# === NAVIGATION ===
st.markdown("---")

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    if st.button("← Back to Main App", use_container_width=True):
        st.switch_page("app.py")

with col2:
    if st.button("🔄 Train New Models", use_container_width=True):
        # Reset training state
        st.session_state.models_trained = False
        st.session_state.data_modeler = None
        st.switch_page("app.py")

with col3:
    st.markdown("")  # Spacer