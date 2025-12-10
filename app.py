"""
Data Preprocessor Agent - Main Streamlit Application
A modular tool for intelligent data cleaning and preprocessing
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Add modules directory to path
modules_path = str(Path(__file__).parent / 'modules')
if modules_path not in sys.path:
    sys.path.insert(0, modules_path)

# Import custom modules
try:
    from data_loader import DataLoader
    from data_analyzer import DataAnalyzer
    from data_cleaner import DataCleaner
    from data_modeler import DataModeler
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()


# Page configuration
st.set_page_config(
    page_title="Data Preprocessor Agent",
    page_icon="🧹",
    layout="wide"
)

# Initialize session state
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = None
if 'data_analyzer' not in st.session_state:
    st.session_state.data_analyzer = None
if 'data_cleaner' not in st.session_state:
    st.session_state.data_cleaner = None
if 'df' not in st.session_state:
    st.session_state.df = None
if 'original_df' not in st.session_state:
    st.session_state.original_df = None  # Store original for analyzer
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
if 'analysis_report' not in st.session_state:
    st.session_state.analysis_report = None  # Store analysis results
if 'data_modeler' not in st.session_state:
    st.session_state.data_modeler = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False


# App Header
st.title("🧹 Data Preprocessor Agent")
st.markdown("Intelligent data cleaning and preprocessing with real-time quality analysis")

# Sidebar - Data Input
st.sidebar.header("📂 Data Input")
input_method = st.sidebar.radio("Choose input method:", ["Upload File", "Load from URL"])

if input_method == "Upload File":
    uploaded_file = st.sidebar.file_uploader(
        "Upload your dataset (CSV or Excel)",
        type=['csv', 'xlsx', 'xls']
    )
    
    if uploaded_file is not None:
        if st.session_state.data_loader is None or \
           st.session_state.data_loader.filename != uploaded_file.name:
            
            loader = DataLoader()
            success, message = loader.load_from_upload(uploaded_file)
            
            if success:
                st.sidebar.success(message)
                st.session_state.data_loader = loader
                st.session_state.df = loader.get_dataframe()
                st.session_state.original_df = loader.get_dataframe().copy()  # Store original
                st.session_state.analysis_done = False
                st.session_state.analysis_report = None  # Clear old analysis
            else:
                st.sidebar.error(message)

else:  # Load from URL
    url = st.sidebar.text_input("Enter CSV URL:")
    if st.sidebar.button("Load Data"):
        if url:
            loader = DataLoader()
            success, message = loader.load_from_url(url)
            
            if success:
                st.sidebar.success(message)
                st.session_state.data_loader = loader
                st.session_state.df = loader.get_dataframe()
                st.session_state.original_df = loader.get_dataframe().copy()  # Store original
                st.session_state.analysis_done = False
                st.session_state.analysis_report = None  # Clear old analysis
            else:
                st.sidebar.error(message)
        else:
            st.sidebar.warning("Please enter a URL")

# Main content
if st.session_state.df is not None:
    df = st.session_state.df
    
    # Tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🔍 Analysis", "🧹 Cleaning", "🤖 Modeling", "📝 Report"])
    
    # TAB 1: Data Overview
    with tab1:
        st.header("Data Overview")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024:.2f} KB")
        
        st.subheader("Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.subheader("Column Information")
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Type': df.dtypes.astype(str),
            'Non-Null': df.count().values,
            'Null': df.isnull().sum().values,
            'Unique': [df[col].nunique() for col in df.columns]
        })
        st.dataframe(col_info, use_container_width=True)
    
    # TAB 2: Data Analysis
    with tab2:
        st.header("Data Quality Analysis")
        
        if st.button("🔍 Run Analysis", type="primary"):
            with st.spinner("Analyzing data quality..."):
                # Always analyze the ORIGINAL dataframe
                analyzer = DataAnalyzer(st.session_state.original_df)
                report = analyzer.generate_full_report()
                
                st.session_state.data_analyzer = analyzer
                st.session_state.analysis_report = report
                st.session_state.analysis_done = True
        
        if st.session_state.analysis_done and st.session_state.analysis_report:
            report = st.session_state.analysis_report
            
            # Critical Issues
            critical_issues = st.session_state.data_analyzer.get_critical_issues()
            if critical_issues:
                st.error("⚠️ Critical Issues Found:")
                for issue in critical_issues:
                    st.markdown(f"- {issue}")
            else:
                st.success("✅ No critical issues detected!")
            
            # Missing Values
            st.subheader("Missing Values Analysis")
            missing = report['missing_values']
            if missing:
                missing_df = pd.DataFrame(missing).T
                missing_df = missing_df.sort_values('percentage', ascending=False)
                st.dataframe(missing_df, use_container_width=True)
            else:
                st.info("No missing values detected!")
            
            # Data Types
            st.subheader("Inferred Data Types")
            types_df = pd.DataFrame(
                list(report['data_types'].items()),
                columns=['Column', 'Inferred Type']
            )
            st.dataframe(types_df, use_container_width=True)
            
            # Outliers
            st.subheader("Outlier Detection")
            outliers = report['outliers']
            if outliers:
                outlier_df = pd.DataFrame(outliers).T
                st.dataframe(outlier_df, use_container_width=True)
            else:
                st.info("No significant outliers detected!")
    
    # TAB 3: Data Cleaning
    with tab3:
        st.header("🧹 Data Cleaning Operations")
        
        if not st.session_state.analysis_done:
            st.warning("⚠️ Please run analysis first (go to the **Analysis** tab)")
        else:
            # Show cleaning status
            current_df = st.session_state.df
            has_missing = current_df.isnull().any().any()
            
            if has_missing:
                missing_count = current_df.isnull().sum().sum()
                st.error(f"❌ Dataset has {missing_count} missing values. Clean all before modeling.")
            else:
                st.success("✅ Dataset is clean! Ready for modeling.")
            
            # Initialize cleaner if not exists
            if st.session_state.data_cleaner is None:
                st.session_state.data_cleaner = DataCleaner(df)
            cleaner = st.session_state.data_cleaner
            
            # Missing Values Section
            st.markdown("---")
            st.subheader("🔧 Handle Missing Values")
            
            # Get missing info from the stored analysis report (based on ORIGINAL data)
            missing_info = st.session_state.analysis_report['missing_values']
            
            if missing_info:
                # Get current dataframe columns (after any cleaning)
                current_columns = cleaner.get_cleaned_dataframe().columns
                
                # Filter missing_info to only show columns that still exist
                existing_missing_info = {k: v for k, v in missing_info.items() if k in current_columns}
                
                if not existing_missing_info:
                    st.success("✅ All columns with missing values have been handled!")
                else:
                    st.info(f"📊 Found **{len(existing_missing_info)}** columns with missing values")
                    
                    # Separate critical and normal issues
                    critical_cols = {k: v for k, v in existing_missing_info.items() if v['action_required']}
                    normal_cols = {k: v for k, v in existing_missing_info.items() if not v['action_required']}
                
                # Critical Issues First (>50% missing)
                if critical_cols:
                    st.markdown("### 🚨 Critical Issues (>50% Missing)")
                    st.warning("These columns have significant missing data and may need to be dropped")
                    
                    for col, info in critical_cols.items():
                        with st.expander(f"⚠️ **{col}** - {info['percentage']}% missing ({info['count']} values)", expanded=False):
                            col_a, col_b = st.columns([2, 1])
                            
                            with col_a:
                                st.markdown(f"""
                                **Column Details:**
                                - Missing: `{info['count']}` out of `{len(df)}` rows
                                - Percentage: `{info['percentage']}%`
                                """)
                            
                            with col_b:
                                st.metric("Missing %", f"{info['percentage']}%", 
                                         delta=f"{info['percentage'] - 50}% over threshold",
                                         delta_color="inverse")
                            
                            st.markdown("---")
                            action = st.radio(
                                "Choose an action:",
                                ["🗑️ Drop Column", "🔧 Impute Values"],
                                key=f"action_{col}",
                                help="Dropping is recommended for columns with >50% missing data"
                            )
                            
                            if action == "🗑️ Drop Column":
                                st.warning("This will permanently remove the column from your dataset")
                                if st.button(f"✓ Confirm Drop", key=f"drop_{col}", type="primary"):
                                    success, msg = cleaner.handle_missing_values(
                                        col, 'drop', drop_column=True
                                    )
                                    if success:
                                        st.success(msg)
                                        st.session_state.df = cleaner.get_cleaned_dataframe()
                                        st.rerun()
                                    else:
                                        st.error(msg)
                            else:
                                strategy = st.selectbox(
                                    "Select imputation method:",
                                    ['mean', 'median', 'mode'],
                                    key=f"strategy_{col}",
                                    help="Mean/Median for numeric, Mode for categorical"
                                )
                                if st.button(f"✓ Apply {strategy.title()}", key=f"impute_{col}", type="primary"):
                                    success, msg = cleaner.handle_missing_values(col, strategy)
                                    if success:
                                        st.success(msg)
                                        st.session_state.df = cleaner.get_cleaned_dataframe()
                                        st.rerun()
                                    else:
                                        st.error(msg)
                
                # Normal Issues (<50% missing)
                if normal_cols:
                    st.markdown("### ✅ Minor Issues (<50% Missing)")
                    st.info("These can be handled with standard imputation methods")
                    
                    for col, info in normal_cols.items():
                        suggested = cleaner.suggest_imputation_strategy(col, info['percentage'])
                        
                        with st.expander(f"📝 **{col}** - {info['percentage']}% missing ({info['count']} values)", expanded=False):
                            col_a, col_b = st.columns([2, 1])
                            
                            with col_a:
                                st.markdown(f"""
                                **Column Details:**
                                - Missing: `{info['count']}` out of `{len(df)}` rows
                                - Percentage: `{info['percentage']}%`
                                - Suggested: `{suggested}`
                                """)
                            
                            with col_b:
                                st.metric("Missing %", f"{info['percentage']}%")
                            
                            st.markdown("---")
                            strategy = st.selectbox(
                                f"Select imputation method (💡 recommended: **{suggested}**):",
                                ['mean', 'median', 'mode', 'ffill', 'bfill', 'drop'],
                                index=['mean', 'median', 'mode', 'ffill', 'bfill', 'drop'].index(suggested) if suggested in ['mean', 'median', 'mode', 'ffill', 'bfill', 'drop'] else 0,
                                key=f"strategy_{col}",
                                help="Choose how to fill missing values"
                            )
                            
                            if st.button(f"✓ Apply {strategy.title()}", key=f"apply_{col}", type="primary"):
                                success, msg = cleaner.handle_missing_values(col, strategy)
                                if success:
                                    st.success(msg)
                                    st.session_state.df = cleaner.get_cleaned_dataframe()
                                    st.rerun()
                                else:
                                    st.error(msg)
            else:
                st.success("✅ No missing values detected! Your data is clean.")
            
            # Other cleaning operations
            st.markdown("---")
            st.subheader("🛠️ Additional Operations")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 🔄 Remove Duplicates")
                st.caption("Remove identical rows from your dataset")
                if st.button("🗑️ Remove Duplicates", use_container_width=True):
                    success, msg = cleaner.remove_duplicates()
                    if success:
                        st.success(msg)
                        st.session_state.df = cleaner.get_cleaned_dataframe()
                        st.rerun()
                    else:
                        st.error(msg)
            
            with col2:
                st.markdown("#### ↩️ Reset Data")
                st.caption("Restore dataset to original state")
                if st.button("🔄 Reset to Original", use_container_width=True):
                    cleaner.reset_to_original()
                    st.session_state.df = cleaner.get_cleaned_dataframe()
                    st.success("Data reset to original state")
                    st.rerun()
    
    # TAB 4: Model Training
    with tab4:
        st.header("🤖 Model Training & Evaluation")
        
        if df.empty:
            st.warning("⚠️ Please load data first")
        else:
            # Check for missing values - BLOCK modeling if data isn't clean
            current_df = st.session_state.df
            has_missing = current_df.isnull().any().any()
            
            if has_missing:
                missing_cols = current_df.columns[current_df.isnull().any()].tolist()
                st.error(f"""
                ⚠️ **Cannot proceed with modeling!**
                
                Your dataset contains missing values in **{len(missing_cols)} column(s)**:
                {', '.join(missing_cols[:10])}{'...' if len(missing_cols) > 10 else ''}
                
                👉 Please go to the **Cleaning** tab and handle all missing values first.
                """)
                
                # Show a big button to go clean
                st.info("💡 **Tip:** Use the Analysis tab to identify issues, then clean them in the Cleaning tab.")
                st.stop()  # Stop rendering the rest of the tab
            
            # Show success message if data is clean
            st.success("✅ Data is clean and ready for modeling!")
            
            # Initialize modeler
            if st.session_state.data_modeler is None:
                st.session_state.data_modeler = DataModeler(st.session_state.df)
            else:
                # Update modeler with current dataframe if it changed
                st.session_state.data_modeler.df = st.session_state.df.copy()
            
            modeler = st.session_state.data_modeler
            
            # Step 1: Select Target Variable
            st.markdown("---")
            st.subheader("🎯 Step 1: Select Target Variable")
            
            # Get AI suggestion
            suggestion = modeler.suggest_target_column()
            
            if suggestion['suggested_column']:
                # Show suggestion prominently
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.success(f"🤖 **AI Recommends:** `{suggestion['suggested_column']}`")
                with col_b:
                    confidence = suggestion['confidence']
                    if confidence >= 70:
                        st.metric("Confidence", f"{confidence:.0f}%", delta="High")
                    elif confidence >= 40:
                        st.metric("Confidence", f"{confidence:.0f}%", delta="Medium")
                    else:
                        st.metric("Confidence", f"{confidence:.0f}%", delta="Low")
                
                with st.expander("📖 Why was this suggested? (Click to expand)"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Column Information:**")
                        st.markdown(f"- **Name:** `{suggestion['suggested_column']}`")
                        st.markdown(f"- **Type:** {suggestion['data_type']}")
                        st.markdown(f"- **Unique Values:** {suggestion['unique_values']}")
                    
                    with col2:
                        st.markdown("**AI Reasoning:**")
                        for i, reason in enumerate(suggestion['reasons'][:3], 1):
                            st.markdown(f"{i}. {reason}")
                    
                    if len(suggestion['all_suggestions']) > 1:
                        st.markdown("---")
                        st.markdown("**Alternative Options:**")
                        for i, alt in enumerate(suggestion['all_suggestions'][1:3], 1):
                            st.markdown(f"**{i}. `{alt['column']}`** (Confidence: {min(100, (alt['score']/100)*100):.0f}%)")
                            st.caption(f"   → {alt['reasons'][0] if alt['reasons'] else 'Alternative option'}")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Use current dataframe columns (after cleaning)
                current_df = st.session_state.df
                
                # Set default to suggested column
                default_index = 0
                if suggestion['suggested_column']:
                    try:
                        default_index = list(current_df.columns).index(suggestion['suggested_column']) + 1
                    except ValueError:
                        default_index = 0
                
                target_column = st.selectbox(
                    "Select target column (or choose different):",
                    options=[''] + list(current_df.columns),
                    index=default_index,
                    help="AI has pre-selected the recommended column, but you can choose any column"
                )
            
            with col2:
                if target_column:
                    problem_type = modeler.detect_problem_type(target_column)
                    st.metric("Problem Type", problem_type.title())
                    
                    # Show if user chose differently from AI
                    if suggestion['suggested_column'] and target_column != suggestion['suggested_column']:
                        st.caption("⚠️ Different from AI suggestion")
                    elif suggestion['suggested_column'] and target_column == suggestion['suggested_column']:
                        st.caption("✅ Matches AI suggestion")
            
            # Step 2: Configure Data Split
            if target_column:
                st.markdown("---")
                st.subheader("📊 Step 2: Configure Data Split")
                
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    test_size = st.slider(
                        "Select test data percentage:",
                        min_value=10,
                        max_value=50,
                        value=20,
                        step=5,
                        help="Percentage of data to use for testing (remaining will be used for training)"
                    )
                    
                    train_size = 100 - test_size
                    st.caption(f"Split: {train_size}% Training / {test_size}% Testing")
                
                with col2:
                    st.metric("Train %", f"{train_size}%")
                    st.metric("Test %", f"{test_size}%")
                
                # Optional: Select columns to drop
                with st.expander("⚙️ Advanced: Select columns to exclude from features"):
                    available_cols = [col for col in current_df.columns if col != target_column]
                    drop_columns = st.multiselect(
                        "Columns to exclude:",
                        options=available_cols,
                        help="Select columns that should not be used as features (e.g., ID columns)"
                    )
                
                # Prepare Data Button
                if st.button("🔧 Prepare Data for Modeling", type="primary"):
                    with st.spinner("Preparing data..."):
                        success, message = modeler.prepare_data(
                            target_column=target_column,
                            test_size=test_size / 100,
                            drop_columns=drop_columns if 'drop_columns' in locals() else None
                        )
                        
                        if success:
                            st.success(message)
                            st.session_state.data_modeler = modeler
                            
                            # Show data split info
                            split_info = modeler.get_data_split_info()
                            st.info(f"""
                            **Data Prepared:**
                            - Total Samples: {split_info['total_samples']}
                            - Training Samples: {split_info['train_samples']}
                            - Testing Samples: {split_info['test_samples']}
                            - Features: {split_info['n_features']}
                            """)
                        else:
                            st.error(message)
            
            # Step 3: Model Selection & Training
            if modeler.X_train is not None:
                st.markdown("---")
                st.subheader("🏗️ Step 3: Select & Train Models")
                
                # Get suggested models
                suggested_models = modeler.suggest_models()
                all_models = modeler.get_available_models()
                
                if modeler.problem_type == 'classification':
                    available = all_models['classification']
                else:
                    available = all_models['regression']
                
                st.info(f"💡 **Recommended models** for your data: {', '.join(suggested_models)}")
                
                # Model selection
                selected_models = st.multiselect(
                    "Select models to train:",
                    options=available,
                    default=suggested_models[:3],  # Pre-select top 3 suggested
                    help="You can select multiple models to compare their performance"
                )
                
                # Train models
                if selected_models:
                    if st.button("🚀 Train Selected Models", type="primary"):
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for i, model_name in enumerate(selected_models):
                            status_text.text(f"Training {model_name}...")
                            
                            success, message, metrics = modeler.train_model(model_name)
                            
                            if success:
                                st.success(f"✅ {message}")
                            else:
                                st.error(f"❌ {message}")
                            
                            progress_bar.progress((i + 1) / len(selected_models))
                        
                        st.session_state.data_modeler = modeler
                        st.session_state.models_trained = True
                        status_text.text("✅ All models trained!")
                        st.balloons()
                        
                        # Redirect to results page
                        st.success("🎉 Training complete! Redirecting to results...")
                        st.info("If not redirected, click the button below:")
                        if st.button("📊 View Results", type="primary"):
                            st.switch_page("results.py")
            
            # Step 4: View Results
            if st.session_state.models_trained and modeler.results:
                st.markdown("---")
                st.subheader("✅ Training Complete!")
                
                # Quick summary
                st.success(f"🎉 Successfully trained {len(modeler.results)} model(s). View detailed results in the **Report** tab.")
                
                # Show best model only
                comparison_df = modeler.compare_models()
                if not comparison_df.empty:
                    if modeler.problem_type == 'classification':
                        best_metric = 'test_accuracy'
                    else:
                        best_metric = 'test_r2'
                    
                    best_model_row = comparison_df.loc[comparison_df[best_metric].idxmax()]
                    st.info(f"🏆 **Best Model:** {best_model_row['Model']} (Score: {best_model_row[best_metric]:.4f})")
                    
                st.markdown("👉 Go to the **Report** tab to see detailed metrics, comparisons, and download options.")
    
    # TAB 5: Report
    with tab4:
        st.header("Cleaning Report")
        
        if st.session_state.data_cleaner:
            cleaner = st.session_state.data_cleaner
            report = cleaner.get_cleaning_report()
            
            st.subheader("Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Actions", report['total_actions'])
            col2.metric("Rows Changed", report['rows_changed'])
            col3.metric("Columns Changed", report['columns_changed'])
            
            st.subheader("Original vs Cleaned")
            comparison = pd.DataFrame({
                'Metric': ['Rows', 'Columns'],
                'Original': [report['original_shape'][0], report['original_shape'][1]],
                'Cleaned': [report['cleaned_shape'][0], report['cleaned_shape'][1]]
            })
            st.dataframe(comparison, use_container_width=True)
            
            if report['actions']:
                st.subheader("Action Log")
                actions_df = pd.DataFrame(report['actions'])
                st.dataframe(actions_df, use_container_width=True)
            
            # Download cleaned data
            st.subheader("Download Cleaned Data")
            csv = cleaner.get_cleaned_dataframe().to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name="cleaned_data.csv",
                mime="text/csv"
            )
        else:
            st.info("No cleaning operations performed yet.")

else:
    # Welcome screen
    st.info("👈 Please upload a dataset or provide a URL to get started!")
    st.markdown("""
    ### Features:
    - 📊 **Data Overview**: Quick statistics and preview
    - 🔍 **Quality Analysis**: Automatic detection of missing values, outliers, and anomalies
    - 🧹 **Smart Cleaning**: Intelligent suggestions for handling data issues
    - 📝 **Audit Trail**: Complete log of all cleaning operations
    
    ### Supported Formats:
    - CSV files
    - Excel files (XLSX, XLS)
    - Direct URL to CSV
    """)