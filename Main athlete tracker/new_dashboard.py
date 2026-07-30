# player_clustering_dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import tempfile
import glob
from datetime import datetime
import sys
import warnings
warnings.filterwarnings('ignore')

# Import your clustering class
sys.path.append('.')  # Add current directory to path

class PlayerClusteringDashboard:
    def __init__(self):
        self.set_page_config()
        self.model_loaded = False
        self.model_package = None
        self.fatigue_model = None
        self.load_model()
        
    def set_page_config(self):
        st.set_page_config(
            page_title="Player Clustering & Fatigue Dashboard",
            page_icon="⚽",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
    def load_model(self):
        """Load the pre-trained clustering model - REMOVE MODEL NAME"""
        try:
            # Try multiple possible model names
            possible_paths = [
                'saved_models/best_player_clustering_model.pkl',
                'saved_models/improved_player_clustering_model.pkl',
                'saved_models/player_clustering_model.pkl'
            ]
            
            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path:
                self.model_package = joblib.load(model_path)
                self.model_loaded = True
                
                st.sidebar.success(f"✅ Pre-trained model loaded")
                st.sidebar.info(f"**Clusters:** {self.model_package['n_clusters']}")  # ← REMOVED MODEL NAME
                st.sidebar.info(f"**Features:** {len(self.model_package['features'])}")
                st.sidebar.info(f"**Silhouette:** {self.model_package['performance_metrics']['silhouette']:.3f}")
                
            else:
                st.sidebar.warning("⚠️ No trained model found in saved_models/")
                if os.path.exists('saved_models'):
                    st.sidebar.info("Available model files: " + ", ".join(os.listdir('saved_models')))
                
        except Exception as e:
            st.error(f"❌ Error loading model: {e}")
    
    def filter_bout_features(self, features_list):
        """Remove C2_B_bouts and C2_C_bouts from feature list"""
        features_to_remove = ['C2_B_bouts', 'C2_C_bouts']
        return [f for f in features_list if f not in features_to_remove]
    
    def run_dashboard(self):
        """Main dashboard interface"""
        st.title("⚽ Player Clustering & Fatigue Dashboard")
        st.markdown("Upload player performance data to predict clusters and analyze fatigue")
        
        # Sidebar
        st.sidebar.header("🔧 Configuration")
        
        # Add fatigue analysis option
        st.sidebar.subheader("Fatigue Analysis")
        enable_fatigue_analysis = st.sidebar.checkbox("Enable Heart Rate Fatigue Indexing", value=True)
        
        # File upload section
        st.header("📁 Upload Player Data")
        
        # Option 1: Upload CSV with pre-calculated metrics
        st.subheader("Option 1: Upload CSV with Performance Metrics")
        csv_file = st.file_uploader(
            "Upload CSV file with calculated metrics",
            type=['csv'],
            help="Upload a CSV file with already calculated performance metrics"
        )
        
        # Option 2: Upload raw parquet files
        st.subheader("Option 2: Upload Raw Parquet Files")
        parquet_files = st.file_uploader(
            "Upload raw parquet files",
            type=['parquet'],
            accept_multiple_files=True,
            help="Upload raw player tracking data in parquet format"
        )
        
        if csv_file:
            self.process_csv_file(csv_file, enable_fatigue_analysis)
        elif parquet_files:
            self.process_parquet_files(parquet_files, enable_fatigue_analysis)
        else:
            self.show_instructions()
    
    def show_instructions(self):
        """Show instructions when no files are uploaded"""
        st.info("👆 Upload files to start clustering analysis")
        
        if self.model_loaded:
            # Show cluster profiles
            st.subheader("🎯 Cluster Profiles from Training")
            
            # Create columns for cluster descriptions
            col1, col2, col3 = st.columns(3)
            
            cluster_sizes = self.model_package['performance_metrics']['cluster_sizes']
            
            with col1:
                st.markdown(f"**🔷 Cluster 0** ({cluster_sizes[0]} players)")
                st.write("**High HR Workload Players**")
                st.write("• High heart rate workload")
                st.write("• Elevated time in high-intensity zones") 
                st.write("• Moderate movement metrics")
                
            with col2:
                st.markdown(f"**🔷 Cluster 1** ({cluster_sizes[1]} players)")
                st.write("**Explosive Performers**")
                st.write("• High explosive movements")
                st.write("• Elite sprint performance")
                st.write("• High-intensity running")
                
            with col3:
                st.markdown(f"**🔷 Cluster 2** ({cluster_sizes[2]} players)")
                st.write("**Balanced Players**")
                st.write("• Moderate across all metrics")
                st.write("• Consistent performance")
                st.write("• Good recovery capacity")
            
            # Show feature information (filtered)
            st.subheader("📋 Required Features")
            filtered_features = self.filter_bout_features(self.model_package['features'])
            features_df = pd.DataFrame({
                'Feature': filtered_features,
                'Category': [self.model_package['feature_categories'][f] for f in filtered_features]
            })
            st.dataframe(features_df, use_container_width=True)
            
            # Download template (without bout features)
            st.subheader("📥 Data Template")
            template_df = self.create_template()
            csv = template_df.to_csv(index=False)
            
            st.download_button(
                label="📋 Download CSV Template",
                data=csv,
                file_name="player_data_template.csv",
                mime="text/csv",
                help="Download a template CSV with the required columns"
            )
        else:
            st.warning("Please train a model first to see cluster profiles and features")
    
    def create_template(self):
        """Create a template CSV for users (without bout features)"""
        if not self.model_loaded:
            return pd.DataFrame()
            
        template_data = {}
        # Use filtered features for template
        filtered_features = self.filter_bout_features(self.model_package['features'])
        
        for feature in filtered_features:
            # Add example values based on feature type
            if feature.startswith('C1'):
                template_data[feature] = [1000.0]  # Distance in meters
            elif feature.startswith('C2'):
                template_data[feature] = [50.0]    # Time in minutes or distance
            elif feature.startswith('C3'):
                template_data[feature] = [500.0]   # Distance in meters
            elif feature.startswith('HR'):
                if 'mean' in feature:
                    template_data[feature] = [150.0]  # BPM
                else:
                    template_data[feature] = [25.0]   # Percentage or score
            else:
                template_data[feature] = [0.0]
        
        template_data['player_name'] = ['Example_Player']
        template_data['team'] = ['Example_Team']
        template_data['total_matches'] = [5]
        template_data['total_minutes'] = [450]
        
        return pd.DataFrame(template_data)
    
    def process_csv_file(self, csv_file, enable_fatigue_analysis):
        """Process uploaded CSV file with pre-calculated metrics"""
        try:
            # Read CSV data
            player_data = pd.read_csv(csv_file)
            st.success(f"✅ Loaded {len(player_data)} players from {csv_file.name}")
            
            # Validate data
            validation_result = self.validate_player_data(player_data)
            if not validation_result['valid']:
                st.error(f"❌ Data validation failed: {validation_result['message']}")
                return
            
            # Make predictions
            predictions = self.predict_players(player_data)
            
            if predictions is not None:
                # Add fatigue analysis if enabled
                if enable_fatigue_analysis:
                    player_data_with_fatigue = self.add_fatigue_analysis(player_data, predictions)
                    self.display_results(predictions, player_data_with_fatigue, enable_fatigue_analysis)
                else:
                    self.display_results(predictions, player_data, enable_fatigue_analysis)
            else:
                st.error("❌ Prediction failed")
                
        except Exception as e:
            st.error(f"❌ Error processing CSV file: {str(e)}")
    
    
    def create_session_list_from_files(self, temp_files):
        """Create session list from uploaded files by reading them directly"""
        session_list = []
        
        for file_path in temp_files:
            try:
                # Read the parquet file to get player information
                df = pd.read_parquet(file_path)
                
                # Check if the file has the required columns
                if 'player_name' in df.columns and 'heart_rate' in df.columns:
                    # Get unique players in this file
                    players_in_file = df['player_name'].unique()
                    
                    for player_name in players_in_file:
                        session_list.append({
                            'player_name': player_name,
                            'match_file': os.path.basename(file_path),
                            'file_path': file_path,
                            'team': self._extract_team_name_from_data(df, player_name)
                        })
                        
                    st.info(f"📁 {os.path.basename(file_path)}: {len(players_in_file)} players found")
                else:
                    st.warning(f"⚠️ {os.path.basename(file_path)}: Missing required columns ('player_name' or 'heart_rate')")
                    
            except Exception as e:
                st.warning(f"⚠️ Could not read {os.path.basename(file_path)}: {e}")
                continue
        
        return session_list

    def process_parquet_files(self, parquet_files, enable_fatigue_analysis):
        """Process uploaded parquet files using the complete HR fatigue indexing pipeline"""
        st.info("🔄 Processing raw parquet files... This may take a few minutes.")
        
        # Save uploaded files temporarily
        temp_files = []
        for uploaded_file in parquet_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.parquet') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_files.append(tmp_file.name)
        
        try:
            # Import the HR fatigue indexing class
            from HEART_RATE_FATIGUE_INDEXING import HRFatigueIndexing
            
            # Initialize the fatigue analyzer
            fatigue_analyzer = HRFatigueIndexing()
            
            with st.spinner("Running complete HR fatigue indexing pipeline..."):
                # Step 1: Create session list manually from uploaded files
                st.info("📋 Step 1: Creating session list from uploaded files...")
                session_list = self.create_session_list_from_uploaded_files(temp_files)
                
                if not session_list:
                    st.error("❌ No valid sessions found in the uploaded files")
                    return
                
                st.success(f"✅ Found {len(session_list)} sessions for fatigue analysis")
                
                # Step 2: Calculate HR metrics using the ORIGINAL HR fatigue indexing methods
                st.info("❤️ Step 2: Calculating comprehensive HR metrics...")
                
                # Use the exact same method as standalone HR fatigue indexing
                all_session_hr_metrics = []
                
                for i, session in enumerate(session_list):
                    player_name = session['player_name']
                    file_path = session['file_path']
                    
                    # Load raw data using HR fatigue indexing method
                    raw_hr_data = fatigue_analyzer._load_raw_hr_data(file_path, player_name)
                    
                    if raw_hr_data is not None:
                        # Calculate HR metrics using the ORIGINAL method from HRFatigueIndexing
                        hr_metrics = fatigue_analyzer._calculate_session_hr_metrics(
                            raw_hr_data, player_name, f"session_{i}"
                        )
                        hr_metrics.update({
                            'player_name': player_name,
                            'match_file': session['match_file'],
                            'team': session['team']
                        })
                        all_session_hr_metrics.append(hr_metrics)
                
                session_hr_metrics = pd.DataFrame(all_session_hr_metrics)
                
                if len(session_hr_metrics) == 0:
                    st.error("❌ Could not calculate HR metrics from the data")
                    return
                
                st.success(f"✅ Calculated HR metrics for {len(session_hr_metrics)} sessions")
                
                # DEBUG: Show what HR metrics were calculated
                with st.expander("🔍 DEBUG: HR Metrics Calculated"):
                    hr_cols = [col for col in session_hr_metrics.columns if col.startswith('HR')]
                    st.write(f"HR columns calculated: {hr_cols}")
                    st.dataframe(session_hr_metrics[['player_name'] + hr_cols].head())
                    
                    # Show statistics for each HR metric
                    for hr_col in hr_cols:
                        if hr_col in session_hr_metrics.columns:
                            st.write(f"{hr_col}: mean={session_hr_metrics[hr_col].mean():.2f}, "
                                f"min={session_hr_metrics[hr_col].min():.2f}, "
                                f"max={session_hr_metrics[hr_col].max():.2f}")
                
                # Step 3: Aggregate to player level using HR fatigue indexing method
                st.info("📊 Step 3: Aggregating player HR metrics...")
                player_hr_df = fatigue_analyzer.aggregate_player_hr_metrics(session_hr_metrics)
                
                st.success(f"✅ Aggregated HR metrics for {len(player_hr_df)} players")
                
                # Step 4: Apply PCA fatigue indexing
                st.info("🎯 Step 4: Applying PCA fatigue indexing...")
                
                # Check if we have enough players for PCA
                if len(player_hr_df) < 3:
                    st.warning(f"⚠️ Only {len(player_hr_df)} players available (need at least 3 for PCA)")
                    # Use simple fatigue scoring
                    player_fatigue_df = self.create_simple_fatigue_scores(player_hr_df)
                else:
                    player_fatigue_df = fatigue_analyzer.apply_pca_fatigue_indexing(player_hr_df)
                
                # Check if PCA was successful
                if player_fatigue_df is not None and 'fatigue_percentage' in player_fatigue_df.columns:
                    st.success("✅ PCA fatigue indexing completed successfully")
                else:
                    st.warning("⚠️ PCA fatigue indexing failed, using simple fatigue scoring")
                    player_fatigue_df = self.create_simple_fatigue_scores(player_hr_df)
                
                # Step 5: Now run clustering separately
                st.info("⚽ Step 5: Running player clustering analysis...")
                from new_validation import ImprovedPlayerClustering
                clusterer = ImprovedPlayerClustering()
                
                # Process files for clustering
                player_match_df, file_stats = clusterer.process_selected_files(temp_files)
                
                if player_match_df is not None:
                    # Aggregate to player level for clustering
                    player_season_df = clusterer.aggregate_season_data(player_match_df)
                    
                    if player_season_df is not None:
                        # Merge fatigue results with clustering data
                        if enable_fatigue_analysis and player_fatigue_df is not None:
                            # Only merge the columns that are available
                            available_fatigue_cols = ['player_name']
                            for col in ['fatigue_percentage', 'fatigue_category', 'fatigue_rank']:
                                if col in player_fatigue_df.columns:
                                    available_fatigue_cols.append(col)
                            
                            if len(available_fatigue_cols) > 1:  # More than just player_name
                                player_season_df = player_season_df.merge(
                                    player_fatigue_df[available_fatigue_cols], 
                                    on='player_name', 
                                    how='left'
                                )
                                st.success(f"✅ Successfully integrated fatigue analysis with clustering")
                            else:
                                st.warning("⚠️ No fatigue columns available to merge")
                        
                        self.display_processed_results(player_season_df, enable_fatigue_analysis)
                    else:
                        st.error("❌ Could not aggregate player data for clustering")
                else:
                    st.error("❌ No valid player data found for clustering")
        
        except Exception as e:
            st.error(f"❌ Error processing parquet files: {str(e)}")
            import traceback
            st.error(f"Detailed error: {traceback.format_exc()}")
        
        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass

    def create_simple_fatigue_scores(self, player_hr_df):
        """Create simple fatigue scores when PCA fails - exclude percentage from output"""
        try:
            st.info("🔄 Creating simple fatigue scores...")
            
            # Use available HR metrics
            hr_columns = [col for col in player_hr_df.columns if col.startswith('HR')]
            st.info(f"Available HR columns: {hr_columns}")
            
            # Priority metrics for fatigue calculation
            priority_metrics = ['HR_mean', 'HR_zone_high_intensity_pct', 'HR_workload']
            metrics_to_use = [m for m in priority_metrics if m in hr_columns]
            
            if not metrics_to_use and hr_columns:
                metrics_to_use = hr_columns[:2]  # Use first 2 available
            
            if not metrics_to_use:
                st.error("❌ No HR metrics available for fatigue calculation")
                return player_hr_df
            
            # Calculate simple fatigue score (internal use only)
            fatigue_scores = np.zeros(len(player_hr_df))
            for metric in metrics_to_use:
                values = player_hr_df[metric].fillna(0)
                if values.max() > values.min():
                    normalized = (values - values.min()) / (values.max() - values.min())
                    fatigue_scores += normalized
            
            fatigue_percentage = (fatigue_scores / len(metrics_to_use)) * 100
            
            # Add to dataframe - ONLY include category, not percentage
            player_hr_df = player_hr_df.copy()
            # DON'T add fatigue_percentage column
            player_hr_df['fatigue_category'] = pd.cut(
                fatigue_percentage,
                bins=[0, 33, 66, 100],
                labels=['Low Fatigue', 'Medium Fatigue', 'High Fatigue'],
                include_lowest=True
            )
            # Keep rank for internal sorting if needed, but don't display
            player_hr_df['fatigue_rank'] = player_hr_df['fatigue_percentage'].rank(ascending=False)
            
            st.success(f"✅ Created fatigue categories for {len(player_hr_df)} players")
            return player_hr_df
            
        except Exception as e:
            st.error(f"❌ Error creating simple fatigue scores: {e}")
            return player_hr_df

    def create_session_list_from_uploaded_files(self, temp_files):
        """Create session list from uploaded files by reading them directly"""
        session_list = []
        
        for file_path in temp_files:
            try:
                # Read the parquet file to get player information
                df = pd.read_parquet(file_path)
                
                # Check if the file has the required columns for HR analysis
                if 'player_name' in df.columns and 'heart_rate' in df.columns:
                    # Get unique players in this file
                    players_in_file = df['player_name'].unique()
                    
                    for player_name in players_in_file:
                        session_list.append({
                            'player_name': player_name,
                            'match_file': os.path.basename(file_path),
                            'file_path': file_path,
                            'team': self._extract_team_name_from_data(df, player_name)
                        })
                        
                    st.info(f"📁 {os.path.basename(file_path)}: {len(players_in_file)} players found")
                else:
                    st.warning(f"⚠️ {os.path.basename(file_path)}: Missing required columns ('player_name' or 'heart_rate')")
                    st.info(f"Available columns: {list(df.columns)}")
                    
            except Exception as e:
                st.warning(f"⚠️ Could not read {os.path.basename(file_path)}: {e}")
                continue
        
        return session_list

    def _extract_team_name_from_data(self, df, player_name):
        """Extract team name from the data if available"""
        try:
            # Try to get team from the data
            player_data = df[df['player_name'] == player_name]
            if 'team' in player_data.columns:
                return player_data['team'].iloc[0]
            elif 'Team' in player_data.columns:
                return player_data['Team'].iloc[0]
            else:
                # Try to extract from filename or use default
                return 'Unknown_Team'
        except:
            return 'Unknown_Team'

    def create_fallback_fatigue_scores(self, player_hr_df):
        """Create fallback fatigue scores when PCA fails"""
        try:
            st.info("🔄 Creating fallback fatigue scores...")
            
            # Use available HR metrics to create simple fatigue scores
            hr_metrics_to_use = []
            
            # Check which HR metrics are available
            hr_columns = [col for col in player_hr_df.columns if col.startswith('HR')]
            st.info(f"Available HR columns for fallback: {hr_columns}")
            
            # Use the most important HR metrics first
            priority_metrics = ['HR_mean', 'HR_zone_high_intensity_pct', 'HR_workload', 'HR_max']
            for metric in priority_metrics:
                if metric in hr_columns:
                    hr_metrics_to_use.append(metric)
            
            # If we don't have priority metrics, use any HR metrics
            if not hr_metrics_to_use and hr_columns:
                hr_metrics_to_use = hr_columns[:2]  # Use first 2 available
            
            if not hr_metrics_to_use:
                st.error("❌ No HR metrics available for fallback fatigue calculation")
                return player_hr_df
            
            st.info(f"Using HR metrics for fallback: {hr_metrics_to_use}")
            
            # Calculate simple fatigue score
            fatigue_scores = np.zeros(len(player_hr_df))
            
            for metric in hr_metrics_to_use:
                # Normalize each metric and add to fatigue score
                values = player_hr_df[metric].fillna(0)
                if values.max() > values.min():  # Avoid division by zero
                    normalized = (values - values.min()) / (values.max() - values.min())
                    fatigue_scores += normalized
                else:
                    fatigue_scores += 0.5  # Default middle value
            
            # Average and convert to percentage
            fatigue_percentage = (fatigue_scores / len(hr_metrics_to_use)) * 100
            
            # Add to dataframe
            player_hr_df = player_hr_df.copy()
            player_hr_df['fatigue_percentage'] = fatigue_percentage
            player_hr_df['fatigue_category'] = pd.cut(
                fatigue_percentage,
                bins=[0, 33, 66, 100],
                labels=['Low Fatigue', 'Medium Fatigue', 'High Fatigue'],
                include_lowest=True
            )
            player_hr_df['fatigue_rank'] = player_hr_df['fatigue_percentage'].rank(ascending=False, method='min')
            
            st.success(f"✅ Created fallback fatigue scores for {len(player_hr_df)} players")
            
            return player_hr_df
            
        except Exception as e:
            st.error(f"❌ Error creating fallback fatigue scores: {e}")
            return player_hr_df

    def calculate_fatigue_for_single_session(self, session_data):
        """Calculate fatigue for a single session using HR fatigue indexing"""
        try:
            from HEART_RATE_FATIGUE_INDEXING import HRFatigueIndexing
            
            fatigue_analyzer = HRFatigueIndexing()
            
            # Create a session list format for the fatigue analyzer
            session_list = []
            for player_name in session_data['player_name'].unique():
                session_list.append({
                    'player_name': player_name,
                    'match_file': 'uploaded_session',
                    'file_path': 'uploaded_data',
                    'team': 'Uploaded Team'
                })
            
            # Calculate HR metrics using the fatigue analyzer's method
            hr_metrics = fatigue_analyzer._calculate_session_hr_metrics(session_data, 'session_player', 'uploaded_session')
            
            return hr_metrics
            
        except Exception as e:
            st.error(f"❌ Error in single session fatigue calculation: {e}")
            return None

    def add_fatigue_analysis(self, player_data, predictions):
        """Add fatigue analysis to player data from CSV using HR metrics"""
        try:
            # Check if we have HR metrics for fatigue calculation
            hr_columns = [col for col in player_data.columns if col.startswith('HR_')]
            
            if len(hr_columns) >= 2:
                st.info("🫀 Calculating fatigue index from HR metrics...")
                
                # Use the HR fatigue indexing class
                from HEART_RATE_FATIGUE_INDEXING import HRFatigueIndexing
                fatigue_analyzer = HRFatigueIndexing()
                
                # Create a temporary session-like structure for PCA
                temp_hr_data = player_data[['player_name'] + hr_columns].copy()
                
                # Apply PCA fatigue indexing
                fatigue_results = fatigue_analyzer.apply_pca_fatigue_indexing(temp_hr_data)
                
                if fatigue_results is not None and 'fatigue_percentage' in fatigue_results.columns:
                    # Merge fatigue results back
                    player_data = player_data.merge(
                        fatigue_results[['player_name', 'fatigue_percentage', 'fatigue_category']],
                        on='player_name',
                        how='left'
                    )
                    st.success("✅ Fatigue analysis completed using PCA indexing")
                else:
                    st.warning("⚠️ Could not calculate fatigue using PCA, using fallback method")
                    # Fallback method
                    player_data = self._calculate_simple_fatigue(player_data)
            else:
                st.warning("⚠️ Insufficient HR metrics for fatigue analysis")
                
        except Exception as e:
            st.error(f"❌ Error in fatigue analysis: {str(e)}")
            # Fallback to simple method
            player_data = self._calculate_simple_fatigue(player_data)
        
        return player_data

    def _calculate_simple_fatigue(self, player_data):
        """Simple fallback fatigue calculation"""
        try:
            hr_columns = [col for col in player_data.columns if col.startswith('HR_')]
            if hr_columns:
                # Simple average of available HR metrics
                fatigue_scores = player_data[hr_columns].mean(axis=1)
                fatigue_percentage = (fatigue_scores - fatigue_scores.min()) / (fatigue_scores.max() - fatigue_scores.min()) * 100
                
                player_data = player_data.copy()
                player_data['fatigue_percentage'] = fatigue_percentage
                player_data['fatigue_category'] = pd.cut(
                    fatigue_percentage,
                    bins=[0, 33, 66, 100],
                    labels=['Low Fatigue', 'Medium Fatigue', 'High Fatigue'],
                    include_lowest=True
                )
        except:
            pass
        
        return player_data
    
    def validate_player_data(self, player_data):
        """Validate that player data has required features (excluding bout features)"""
        if not self.model_loaded:
            return {'valid': False, 'message': 'No model loaded'}
        
        # Use filtered features for validation (remove bout features)
        required_features = self.filter_bout_features(self.model_package['features'])
        missing_features = [f for f in required_features if f not in player_data.columns]
        
        if missing_features:
            return {
                'valid': False, 
                'message': f'Missing {len(missing_features)} required features: {missing_features[:5]}...'
            }
        
        return {'valid': True, 'message': 'Data validation passed'}
    
    def predict_players(self, player_data):
        """Predict clusters for players (handles bout features in model if present)"""
        if not self.model_loaded:
            st.error("❌ No trained model available")
            return None
        
        try:
            predictions = []
            
            for idx, player_row in player_data.iterrows():
                # Prepare single player data
                player_df = pd.DataFrame([player_row])
                
                # Handle missing features by adding them with default values
                for feature in self.model_package['features']:
                    if feature not in player_df.columns:
                        player_df[feature] = 0  # Default value for missing features
                
                X = player_df[self.model_package['features']].fillna(0)
                X_scaled = self.model_package['scaler'].transform(X)
                
                # Make prediction
                model = self.model_package['model']
                if hasattr(model, 'predict'):
                    labels = model.predict(X_scaled)
                else:
                    labels = model.fit_predict(X_scaled)
                
                # Get probabilities if available
                probabilities = None
                confidence = 1.0
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(X_scaled)
                    confidence = np.max(probabilities, axis=1)[0]
                
                prediction = {
                    'player_name': player_row.get('player_name', f'Player_{idx}'),
                    'team': player_row.get('team', 'Unknown'),
                    'total_matches': player_row.get('total_matches', 1),
                    'total_minutes': player_row.get('total_minutes', 90),
                    'cluster': labels[0],
                    'confidence': confidence
                }
                
                # Add probabilities for each cluster
                if probabilities is not None:
                    for i in range(probabilities.shape[1]):
                        prediction[f'cluster_{i}_probability'] = probabilities[0, i]
                
                predictions.append(prediction)
            
            return pd.DataFrame(predictions)
            
        except Exception as e:
            st.error(f"❌ Prediction error: {e}")
            return None
    
    def display_processed_results(self, player_season_df, enable_fatigue_analysis):
        """Display results for processed parquet files"""
        if not self.model_loaded:
            st.error("❌ No trained model available for predictions")
            return
        
        # Make predictions
        predictions = self.predict_players(player_season_df)
        
        if predictions is not None:
            self.display_results(predictions, player_season_df, enable_fatigue_analysis)
    
    def display_results(self, predictions_df, original_data=None, enable_fatigue_analysis=False):
        """Display clustering results with fatigue analysis"""
        st.header("🎯 Clustering Results")
        
        # Display summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Players Analyzed", len(predictions_df))
        
        with col2:
            clusters_found = predictions_df['cluster'].nunique()
            st.metric("Clusters Found", clusters_found)
        
        with col3:
            avg_confidence = predictions_df['confidence'].mean()
            st.metric("Avg Confidence", f"{avg_confidence:.1%}")
        
        with col4:
            if enable_fatigue_analysis and 'fatigue_category' in original_data.columns:
                # Show fatigue distribution instead of percentage
                high_fatigue_count = (original_data['fatigue_category'] == 'High Fatigue').sum()
                st.metric("High Fatigue Players", high_fatigue_count)
            else:
                most_common = predictions_df['cluster'].mode()[0]
                st.metric("Most Common", f"Cluster {most_common}")
        
        # Cluster distribution and fatigue analysis
        if enable_fatigue_analysis and 'fatigue_category' in original_data.columns:
            self.display_fatigue_analysis(original_data, predictions_df)
        
        # Cluster distribution
        st.subheader("📈 Cluster Distribution")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            cluster_counts = predictions_df['cluster'].value_counts().sort_index()
            fig = px.pie(
                values=cluster_counts.values,
                names=[f'Cluster {i}' for i in cluster_counts.index],
                color_discrete_sequence=px.colors.qualitative.Set3,
                title="Player Distribution Across Clusters",
                hole=0.4
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.write("**Cluster Counts:**")
            for cluster_id, count in cluster_counts.items():
                percentage = (count / len(predictions_df)) * 100
                st.write(f"**Cluster {cluster_id}:** {count} players ({percentage:.1f}%)")
        
        # Player details table
        st.subheader("👥 Player Details")
        
        # Merge fatigue data if available
        if enable_fatigue_analysis and 'fatigue_category' in original_data.columns:
            # Only include fatigue_category, exclude fatigue_percentage
            display_df = predictions_df.merge(
                original_data[['player_name', 'fatigue_category']],  # ← REMOVED fatigue_percentage
                on='player_name', 
                how='left'
            )
        else:
            display_df = predictions_df
        
        # Cluster filter
        selected_cluster = st.selectbox(
            "Filter by Cluster:",
            ["All Clusters"] + [f"Cluster {i}" for i in sorted(predictions_df['cluster'].unique())]
        )
        
        if selected_cluster != "All Clusters":
            cluster_num = int(selected_cluster.split()[-1])
            filtered_df = display_df[display_df['cluster'] == cluster_num]
        else:
            filtered_df = display_df
        
        # Display player table - EXCLUDE fatigue_percentage
        display_columns = ['player_name', 'team', 'cluster', 'confidence']
        
        # Add fatigue category if available, but NOT fatigue_percentage
        if enable_fatigue_analysis and 'fatigue_category' in filtered_df.columns:
            display_columns.extend(['fatigue_category'])  # ← Only category, no percentage
        
        if 'total_matches' in predictions_df.columns:
            display_columns.insert(2, 'total_matches')
        if 'total_minutes' in predictions_df.columns:
            display_columns.insert(3, 'total_minutes')
        
        # Add probability columns if they exist
        prob_columns = [col for col in predictions_df.columns if col.startswith('cluster_') and col.endswith('_probability')]
        display_columns.extend(prob_columns)
        
        st.dataframe(
            filtered_df[display_columns].sort_values(['cluster', 'confidence'], ascending=[True, False]),
            use_container_width=True,
            height=400
        )
        
        # Feature analysis (if original data is available) - using filtered features
        if original_data is not None:
            self.show_feature_analysis(original_data, predictions_df)
        
        # Download results - also exclude fatigue_percentage from download
        self.add_download_option(display_df)
        
        # Cluster interpretation guide
        self.show_cluster_guide()

    def display_fatigue_analysis(self, original_data, predictions_df):
        """Display fatigue analysis results WITHOUT percentage"""
        st.subheader("🫀 Heart Rate Fatigue Analysis")
        
        # Merge data
        analysis_df = original_data.merge(predictions_df[['player_name', 'cluster']], on='player_name')
        
        # Fatigue distribution by cluster
        col1, col2 = st.columns(2)
        
        with col1:
            # Fatigue distribution pie chart
            fatigue_counts = analysis_df['fatigue_category'].value_counts()
            fig = px.pie(
                values=fatigue_counts.values,
                names=fatigue_counts.index,
                title="Fatigue Level Distribution",
                color_discrete_sequence=['green', 'orange', 'red']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Fatigue count by cluster (instead of average percentage)
            cluster_fatigue = analysis_df.groupby(['cluster', 'fatigue_category']).size().unstack(fill_value=0)
            fig = px.bar(
                cluster_fatigue,
                title="Fatigue Distribution by Cluster",
                color_discrete_sequence=['green', 'orange', 'red'],
                barmode='group'
            )
            fig.update_layout(
                xaxis_title="Cluster", 
                yaxis_title="Number of Players",
                showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Show top fatigued players (using category only)
        st.subheader("🔥 Most Fatigued Players")
        most_fatigued = analysis_df[analysis_df['fatigue_category'] == 'High Fatigue'][
            ['player_name', 'fatigue_category', 'cluster', 'team']
        ].head(5)
        st.dataframe(most_fatigued, use_container_width=True)
        
        # Fatigue vs Performance metrics (using category instead of percentage)
        st.write("**Fatigue vs Performance Metrics**")
        
        # Select metric to compare with fatigue
        available_metrics = [col for col in analysis_df.columns if col.startswith(('C1', 'C2', 'C3', 'HR'))]
        if available_metrics:
            selected_metric = st.selectbox("Select performance metric:", available_metrics[:10])
            
            if selected_metric:
                fig = px.box(
                    analysis_df,
                    x='fatigue_category',
                    y=selected_metric,
                    color='fatigue_category',
                    title=f"Performance by Fatigue Level - {selected_metric}",
                    color_discrete_sequence=['green', 'orange', 'red']
                )
                fig.update_layout(
                    xaxis_title="Fatigue Category",
                    yaxis_title=selected_metric
                )
    
    def show_feature_analysis(self, original_data, predictions_df):
        """Show feature analysis by cluster (using filtered features)"""
        st.subheader("🔍 Feature Analysis by Cluster")
        
        # Merge predictions with original data
        analysis_df = original_data.merge(predictions_df[['player_name', 'cluster']], on='player_name')
        
        # Select feature to analyze (using filtered features)
        available_features = self.filter_bout_features([f for f in self.model_package['features'] if f in analysis_df.columns])
        
        if available_features:
            selected_feature = st.selectbox(
                "Select feature to analyze:",
                available_features
            )
            
            if selected_feature:
                # Create box plot
                fig = px.box(
                    analysis_df,
                    x='cluster',
                    y=selected_feature,
                    title=f"{selected_feature} Distribution by Cluster",
                    color='cluster',
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig.update_layout(
                    xaxis_title="Cluster",
                    yaxis_title=selected_feature,
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show statistics
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**📊 Cluster Statistics:**")
                    cluster_stats = analysis_df.groupby('cluster')[selected_feature].agg(['mean', 'std', 'min', 'max']).round(2)
                    st.dataframe(cluster_stats, use_container_width=True)
                
                with col2:
                    st.write("**📈 Overall Statistics:**")
                    overall_stats = pd.DataFrame({
                        'Statistic': ['Mean', 'Std Dev', 'Min', 'Max'],
                        'Value': [
                            analysis_df[selected_feature].mean().round(2),
                            analysis_df[selected_feature].std().round(2),
                            analysis_df[selected_feature].min().round(2),
                            analysis_df[selected_feature].max().round(2)
                        ]
                    })
                    st.dataframe(overall_stats, use_container_width=True, hide_index=True)
    
    def show_cluster_guide(self):
        """Show cluster interpretation guide"""
        st.subheader("🎯 Cluster Interpretation Guide")
        
        if not self.model_loaded:
            return
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**🔷 Cluster 0: High HR Workload**")
            st.write("These players show:")
            st.write("• High cardiovascular demand")
            st.write("• Significant time in high-intensity zones")
            st.write("• Potentially lower movement efficiency")
            
        with col2:
            st.markdown("**🔷 Cluster 1: Explosive Performers**")
            st.write("These players show:")
            st.write("• Excellent explosive power")
            st.write("• High-speed running capability")
            st.write("• Strong acceleration/deceleration")
            
        with col3:
            st.markdown("**🔷 Cluster 2: Balanced Players**")
            st.write("These players show:")
            st.write("• Well-rounded performance profile")
            st.write("• Good cardiovascular efficiency")
            st.write("• Consistent across all metrics")
    
    def add_download_option(self, predictions_df):
        """Add download option for results - exclude fatigue_percentage"""
        st.subheader("💾 Download Results")
        
        # Remove fatigue_percentage column if it exists
        download_df = predictions_df.copy()
        if 'fatigue_percentage' in download_df.columns:
            download_df = download_df.drop('fatigue_percentage', axis=1)
        
        csv = download_df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download Clustering Results (CSV)",
            data=csv,
            file_name=f"player_clustering_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            help="Download the complete clustering results as a CSV file"
        )

def main():
    dashboard = PlayerClusteringDashboard()
    dashboard.run_dashboard()

if __name__ == "__main__":
    main()