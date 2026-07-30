import os
import pandas as pd
import numpy as np
import glob
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class RealTimeSubstitutionML:
    def __init__(self):
        self.performance_drop_threshold = 0.25
        self.baseline_minutes = 20
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'external_load_drop', 'efficiency_drop', 'internal_load_current',
            'match_minute', 'data_completeness', 'heart_rate_trend',
            'speed_variance', 'acceleration_frequency'
        ]
    
    def find_data_files_by_month(self, root_dirs):
        """Find files organized by month in your specific folder structure"""
        print("🔍 Searching for data files by month...")
        
        monthly_files = {}
        
        for root_dir in root_dirs:
            print(f"📁 Scanning: {root_dir}")
            
            # Look for year folders first (2020)
            year_pattern = os.path.join(root_dir, '*')
            year_folders = [f for f in glob.glob(year_pattern) if os.path.isdir(f)]
            
            for year_folder in year_folders:
                print(f"  📅 Found year folder: {os.path.basename(year_folder)}")
                
                # Now look for month folders (2020-06, 2020-07, etc.)
                month_pattern = os.path.join(year_folder, '2020-*')
                month_folders = [f for f in glob.glob(month_pattern) if os.path.isdir(f)]
                
                for month_folder in month_folders:
                    month_name = os.path.basename(month_folder)  # 2020-06, 2020-07, etc.
                    print(f"    📊 Checking month: {month_name}")
                    
                    # Find all CSV and Parquet files in this month (including date subfolders)
                    csv_files = glob.glob(os.path.join(month_folder, '**', '*.csv'), recursive=True)
                    parquet_files = glob.glob(os.path.join(month_folder, '**', '*.parquet'), recursive=True)
                    
                    if csv_files or parquet_files:
                        monthly_files[month_name] = {
                            'csv_files': csv_files,
                            'parquet_files': parquet_files,
                            'all_files': csv_files + parquet_files
                        }
                        
                        print(f"    ✅ {month_name}: {len(csv_files)} CSV, {len(parquet_files)} Parquet")
        
        return monthly_files
    
    def create_temporal_split(self, monthly_files, train_months=None, val_months=None, test_months=None):
        """Split data temporally by months - now using 2020-06, 2020-07, etc."""
        print("🎯 Creating temporal train/validation/test split...")
        
        # Sort months chronologically
        all_months = sorted(monthly_files.keys())
        print(f"📅 Found months: {all_months}")
        
        if not all_months:
            print("❌ No months found for splitting!")
            return None
            
        if train_months is None:
            # Use chronological split based on your months
            if len(all_months) >= 3:
                train_months = all_months[:2]  # First 2 months (e.g., 2020-06, 2020-07)
                val_months = [all_months[2]]   # Third month (e.g., 2020-08)
                test_months = all_months[3:]   # Remaining months (e.g., 2020-09)
            elif len(all_months) == 2:
                train_months = [all_months[0]]  # First month
                val_months = [all_months[1]]    # Second month
                test_months = []                # No test data
            else:
                # Only one month - use 80/20 split
                train_months = all_months
                val_months = []
                test_months = []
        
        print(f"   🏋️ Training months: {train_months}")
        print(f"   📊 Validation months: {val_months}")
        print(f"   🧪 Test months: {test_months}")
        
        # Collect files for each split
        train_files = []
        val_files = []
        test_files = []
        
        for month, files_dict in monthly_files.items():
            if month in train_months:
                train_files.extend(files_dict['all_files'])
            elif month in val_months:
                val_files.extend(files_dict['all_files'])
            elif month in test_months:
                test_files.extend(files_dict['all_files'])
        
        print(f"   📁 Training files: {len(train_files)}")
        print(f"   📁 Validation files: {len(val_files)}")
        print(f"   📁 Test files: {len(test_files)}")
        
        return {
            'train': train_files,
            'validation': val_files,
            'test': test_files
        }
    
    def debug_data_loading(self, file_list, split_name):
        """Debug why files aren't being processed"""
        print(f"\n🔍 DEBUGGING {split_name} data loading...")
        
        issues = {
            'file_not_found': 0,
            'empty_file': 0,
            'missing_columns': 0,
            'insufficient_data': 0,
            'processing_errors': 0,
            'success': 0
        }
        
        for i, file_path in enumerate(file_list[:10]):  # Check first 10 files
            try:
                print(f"\n--- File {i+1}: {os.path.basename(file_path)} ---")
                
                # Check if file exists and has content
                if not os.path.exists(file_path):
                    print("   ❌ File not found")
                    issues['file_not_found'] += 1
                    continue
                    
                if os.path.getsize(file_path) == 0:
                    print("   ❌ Empty file")
                    issues['empty_file'] += 1
                    continue
                
                # Try to load data
                df = self.load_data_file(file_path)
                if df is None or df.empty:
                    print("   ❌ Could not load data or empty DataFrame")
                    issues['empty_file'] += 1
                    continue
                    
                print(f"   📊 Loaded: {len(df)} rows, {len(df.columns)} columns")
                print(f"   Columns: {list(df.columns)}")
                
                # Check for required columns
                required_cols = ['speed']
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    print(f"   ❌ Missing columns: {missing_cols}")
                    issues['missing_columns'] += 1
                    continue
                
                # Check data quality
                if len(df) < 60:
                    print(f"   ❌ Insufficient data: {len(df)} rows (need at least 60)")
                    issues['insufficient_data'] += 1
                    continue
                    
                # Try processing
                processed_df = self.process_with_pca_metrics(df, file_path)
                if processed_df is not None:
                    print("   ✅ Successfully processed")
                    issues['success'] += 1
                else:
                    print("   ❌ Processing failed")
                    issues['processing_errors'] += 1
                    
            except Exception as e:
                print(f"   ❌ Unexpected error: {e}")
                issues['processing_errors'] += 1
        
        print(f"\n📋 {split_name} DIAGNOSTICS SUMMARY:")
        for issue_type, count in issues.items():
            print(f"   {issue_type}: {count}")
    
    def load_and_process_files(self, file_list, split_name):
        """Load and process files for a specific split using your PCA metrics"""
        print(f"📂 Processing {split_name} split ({len(file_list)} files)...")
        
        all_data = []
        processed_count = 0
        error_count = 0
        
        for i, file_path in enumerate(file_list):
            if i % 50 == 0:  # Progress update every 50 files
                print(f"   Processing {i+1}/{len(file_list)}...")
            
            try:
                df = self.load_data_file(file_path)
                if df is not None and not df.empty:
                    processed_df = self.process_with_pca_metrics(df, file_path)
                    if processed_df is not None:
                        all_data.append(processed_df)
                        processed_count += 1
                    else:
                        error_count += 1
                else:
                    error_count += 1
            except Exception as e:
                error_count += 1
                if error_count <= 5:  # Print first 5 errors only
                    print(f"   ❌ Error processing {os.path.basename(file_path)}: {e}")
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            print(f"   ✅ {split_name}: {processed_count}/{len(file_list)} files processed, {len(combined_df)} sessions")
            print(f"   ❌ {split_name}: {error_count} files failed")
            return combined_df
        else:
            print(f"   ❌ No data processed for {split_name}")
            return None
    
    def load_data_file(self, file_path):
        """Load data from either CSV or Parquet file"""
        try:
            if file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path)
            else:
                df = pd.read_csv(file_path)
            
            # Basic validation
            if df.empty:
                return None
                
            return df
            
        except Exception as e:
            return None
    
    def process_with_pca_metrics(self, df, file_path):
        """Apply your PCA composite index logic to raw data"""
        try:
            # Basic preprocessing
            df_clean = self.clean_data(df)
            if len(df_clean) < 60:  # Need at least 1 minute of data
                return None
            
            # Calculate ALL your PCA metrics (17 original variables + HR metrics)
            pca_features = self.calculate_all_pca_metrics(df_clean)
            
            # Add basic session info
            pca_features['duration_seconds'] = len(df_clean)
            
            # Extract player name from filename
            filename = os.path.basename(file_path)
            pca_features['player_name'] = self.extract_player_name(filename)
            pca_features['file_name'] = filename
            pca_features['month'] = self.extract_month_from_path(file_path)
            
            return pd.DataFrame([pca_features])
            
        except Exception as e:
            return None
    
    def calculate_all_pca_metrics(self, df):
        """Calculate ALL your PCA metrics (17 original variables + HR metrics)"""
        features = {}
        
        try:
            # Calculate speed in km/h
            speed_kmh = df['speed'] * 3.6 if 'speed' in df.columns else np.zeros(len(df))
            
            # SPEED ZONES (C2 and C3 variables)
            features['C2_A'] = np.sum((speed_kmh >= 21) & (speed_kmh < 24))
            features['C2_B'] = np.sum(speed_kmh >= 24)
            features['C3_B'] = np.sum((speed_kmh >= 12) & (speed_kmh < 18))
            features['C3_C'] = np.sum((speed_kmh >= 18) & (speed_kmh < 21))
            features['C1_G'] = np.sum((speed_kmh >= 6) & (speed_kmh < 12))
            
            features['C2_C'] = features['C2_A']
            features['C3_D'] = features['C3_C']
            
            # ACCELERATION VARIABLES (C1 variables)
            if all(col in df.columns for col in ['accl_x', 'accl_y', 'accl_z']):
                accel_data = np.sqrt(df['accl_x']**2 + df['accl_y']**2 + df['accl_z']**2)
                accel_magnitude = np.abs(accel_data - 9.8)
            else:
                accel_magnitude = np.zeros(len(df))
            
            features['C1_A'] = np.sum((accel_magnitude >= 2) & (accel_magnitude < 3))
            features['C1_B'] = np.sum((accel_magnitude >= 3) & (accel_magnitude < 4))
            features['C1_C'] = np.sum((accel_magnitude >= 4) & (accel_magnitude < 5))
            features['C1_D'] = np.sum((accel_magnitude >= 5) & (accel_magnitude < 6))
            
            # Deceleration variables
            if len(speed_kmh) > 1:
                speed_diff = np.diff(speed_kmh)
                decel_magnitude = np.abs(speed_diff[speed_diff < 0])
                features['C1_E'] = np.sum((decel_magnitude >= 2) & (decel_magnitude < 3))
            else:
                features['C1_E'] = 0
            
            # Explosive distance
            explosive_mask = accel_magnitude > 1.12
            features['C1_F'] = np.sum(speed_kmh[explosive_mask]) / 3.6 if np.sum(explosive_mask) > 0 else 0
            
            # Average speed and energy expenditure
            features['C3_A'] = np.mean(speed_kmh) if len(speed_kmh) > 0 else 0
            features['C3_E'] = self.estimate_energy_expenditure(df['heart_rate'] if 'heart_rate' in df.columns else np.zeros(len(df)), speed_kmh)
            
            # High metabolic load
            high_metabolic_mask = (speed_kmh > 18) | (accel_magnitude > 3)
            features['C3_F'] = np.sum(high_metabolic_mask)
            features['C3_G'] = np.sum(speed_kmh[high_metabolic_mask]) / 3.6 if np.sum(high_metabolic_mask) > 0 else 0
            
            # HR METRICS
            hr_data = df['heart_rate'].values if 'heart_rate' in df.columns else np.zeros(len(df))
            
            if len(hr_data) > 0 and np.any(hr_data > 0):
                features['HR_mean'] = np.mean(hr_data)
                features['HR_std'] = np.std(hr_data)
                features['HR_max'] = np.max(hr_data)
                features['HRV_RMSSD'] = self.calculate_rmssd(hr_data)
                
                hr_max_estimated = 195
                features['HR_zone4_time'] = np.sum((hr_data >= 0.8 * hr_max_estimated) & (hr_data < 0.9 * hr_max_estimated))
                features['HR_zone5_time'] = np.sum(hr_data >= 0.9 * hr_max_estimated)
                features['HR_slope'] = self.calculate_trend(hr_data)
                features['HR_auc'] = np.trapz(hr_data)
                features['TRIMP'] = self.calculate_trimp(hr_data, hr_max_estimated)
            else:
                # Set default values if no HR data
                features.update({
                    'HR_mean': 0, 'HR_std': 0, 'HR_max': 0, 'HRV_RMSSD': 0,
                    'HR_zone4_time': 0, 'HR_zone5_time': 0, 'HR_slope': 0,
                    'HR_auc': 0, 'TRIMP': 0
                })
            
            return features
            
        except Exception as e:
            # Return default features if calculation fails
            default_features = {
                'C2_A': 0, 'C2_B': 0, 'C3_B': 0, 'C3_C': 0, 'C1_G': 0,
                'C2_C': 0, 'C3_D': 0, 'C1_A': 0, 'C1_B': 0, 'C1_C': 0,
                'C1_D': 0, 'C1_E': 0, 'C1_F': 0, 'C3_A': 0, 'C3_E': 0,
                'C3_F': 0, 'C3_G': 0, 'HR_mean': 0, 'HR_std': 0, 'HR_max': 0,
                'HRV_RMSSD': 0, 'HR_zone4_time': 0, 'HR_zone5_time': 0,
                'HR_slope': 0, 'HR_auc': 0, 'TRIMP': 0
            }
            return default_features
    
    def calculate_composite_indices(self, pca_features):
        """Calculate composite indices from PCA features"""
        try:
            # Use your PCA methodology to create composite indices
            # This is a simplified version - you can replace with your actual PCA weights
            
            # External Load (based on movement metrics)
            external_load = (
                pca_features['C1_F'] * 0.3 +  # Explosive distance
                pca_features['C2_B'] * 0.4 +  # High-speed actions  
                pca_features['C3_G'] * 0.3    # High-metabolic distance
            )
            
            # Internal Load (based on HR metrics)
            internal_load = (
                pca_features['HR_mean'] * 0.4 +
                pca_features['TRIMP'] * 0.3 +
                pca_features['HR_zone5_time'] * 0.3
            )
            
            # Efficiency score
            efficiency = external_load / (internal_load + 0.1) if internal_load > 0 else 0
            
            return {
                'external_load_index': external_load,
                'internal_load_index': internal_load,
                'efficiency_score': efficiency
            }
        except Exception as e:
            return {
                'external_load_index': 0,
                'internal_load_index': 0,
                'efficiency_score': 0
            }
    
    def extract_player_name(self, filename):
        """Extract player name from filename like '2020-06-16-TeamA-2d44f941-2f24-4fc2-afa8-611a091f2e93'"""
        try:
            parts = filename.split('-')
            if len(parts) >= 4:
                team = parts[3]  # TeamA
                player_id = parts[4].split('.')[0] if '.' in parts[4] else parts[4]
                return f"{team}-{player_id}"
            return "unknown"
        except:
            return "unknown"
    
    def extract_month_from_path(self, file_path):
        """Extract month from file path"""
        try:
            path_parts = file_path.split(os.sep)
            for part in path_parts:
                if part.startswith('2020-'):
                    return part
            return "unknown"
        except:
            return "unknown"
    
    def clean_data(self, df):
        """Clean the raw data"""
        try:
            # Create datetime if not exists
            if 'datetime' not in df.columns and 'time' in df.columns:
                df['datetime'] = pd.to_datetime(df['time'], format='%H:%M:%S.%f', errors='coerce')
            
            if 'datetime' in df.columns:
                df = df.dropna(subset=['datetime'])
                df = df.sort_values('datetime')
            
            # Filter reasonable values
            if 'heart_rate' in df.columns:
                df = df[(df['heart_rate'] > 40) & (df['heart_rate'] < 220)]
            if 'speed' in df.columns:
                df = df[(df['speed'] >= 0) & (df['speed'] <= 15)]
            
            return df.reset_index(drop=True)
            
        except Exception as e:
            return df
    
    # Your existing helper methods for HR calculations
    def calculate_rmssd(self, hr_data):
        if len(hr_data) < 2: return 0
        differences = np.diff(hr_data)
        return np.sqrt(np.mean(differences ** 2))
    
    def calculate_trend(self, data):
        if len(data) < 2: return 0
        x = np.arange(len(data))
        slope, _ = np.polyfit(x, data, 1)
        return slope
    
    def estimate_energy_expenditure(self, hr_data, speed_data):
        if len(hr_data) == 0: return 0
        avg_hr = np.mean(hr_data)
        avg_speed = np.mean(speed_data) if len(speed_data) > 0 else 0
        time_seconds = len(hr_data)
        return (avg_hr / 100) * avg_speed * time_seconds / 1000
    
    def calculate_trimp(self, hr_data, hr_max):
        if len(hr_data) == 0: return 0
        hr_reserve = (hr_data - 60) / (hr_max - 60)
        return np.sum(hr_reserve * 0.64 * np.exp(1.92 * hr_reserve))
    
    def create_ml_dataset(self, df, split_name):
        """Create ML dataset from processed PCA data"""
        print(f"🎯 Creating ML dataset for {split_name}...")
        
        features_list = []
        targets_list = []
        session_info = []
        
        # Group by player to create temporal sequences
        for player, player_data in df.groupby('player_name'):
            if len(player_data) < 2:  # Need multiple sessions per player
                continue
                
            # Sort by file name to maintain temporal order
            player_data = player_data.sort_values('file_name')
            
            # Use first session as baseline for this player
            baseline_session = player_data.iloc[0]
            baseline_composite = self.calculate_composite_indices(baseline_session)
            
            for i in range(1, len(player_data)):
                current_session = player_data.iloc[i]
                current_composite = self.calculate_composite_indices(current_session)
                
                # Calculate performance changes from baseline using PCA composite indices
                external_drop = (baseline_composite['external_load_index'] - current_composite['external_load_index']) / baseline_composite['external_load_index'] if baseline_composite['external_load_index'] > 0 else 0
                efficiency_drop = (baseline_composite['efficiency_score'] - current_composite['efficiency_score']) / baseline_composite['efficiency_score'] if baseline_composite['efficiency_score'] > 0 else 0
                
                # Create feature vector using PCA metrics
                feature_vector = [
                    external_drop,
                    efficiency_drop,
                    current_composite['internal_load_index'],
                    0.5,  # Simulated match minute
                    1.0,  # Data completeness
                    (current_session['HR_mean'] - baseline_session['HR_mean']) / baseline_session['HR_mean'] if baseline_session['HR_mean'] > 0 else 0,
                    current_session['C3_A'] / (baseline_session['C3_A'] + 0.1) if baseline_session['C3_A'] > 0 else 0,  # Speed variance
                    current_session['C1_F'] / (baseline_session['C1_F'] + 0.1) if baseline_session['C1_F'] > 0 else 0   # Acceleration frequency
                ]
                
                # Create target based on your 25% rule
                target = 1 if (external_drop >= 0.25 or efficiency_drop >= 0.25) else 0
                
                features_list.append(feature_vector)
                targets_list.append(target)
                session_info.append({
                    'player': player,
                    'split': split_name,
                    'external_drop': external_drop,
                    'efficiency_drop': efficiency_drop
                })
        
        if features_list:
            X = np.array(features_list)
            y = np.array(targets_list)
            print(f"   📊 {split_name}: {X.shape[0]} samples, {np.sum(y)} substitutions needed")
            return X, y, session_info
        else:
            print(f"   ❌ No ML data created for {split_name}")
            return None, None, None
    
    def train_model_with_temporal_split(self, root_dirs):
        """Train model with proper temporal splitting by months"""
        print("🤖 Training with Temporal Split...")
        
        # Find files organized by month
        monthly_files = self.find_data_files_by_month(root_dirs)
        
        if not monthly_files:
            print("❌ No monthly data found!")
            return None
        
        # Create temporal split
        splits = self.create_temporal_split(monthly_files)
        
        # Debug data loading issues
        self.debug_data_loading(splits['train'][:10], 'Training')
        
        # Process each split
        train_data = self.load_and_process_files(splits['train'], 'Training')
        val_data = self.load_and_process_files(splits['validation'], 'Validation') 
        test_data = self.load_and_process_files(splits['test'], 'Test')
        
        if train_data is None:
            print("❌ No training data available")
            return None
        
        # Create ML datasets for each split
        X_train, y_train, train_info = self.create_ml_dataset(train_data, 'Training')
        X_val, y_val, val_info = self.create_ml_dataset(val_data, 'Validation') if val_data is not None else (None, None, None)
        X_test, y_test, test_info = self.create_ml_dataset(test_data, 'Test') if test_data is not None else (None, None, None)
        
        if X_train is None:
            print("❌ No training features created")
            return None
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val) if X_val is not None else None
        X_test_scaled = self.scaler.transform(X_test) if X_test is not None else None
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Comprehensive evaluation
        self.evaluate_temporal_model(X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test)
        
        return self.model
    
    def evaluate_temporal_model(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """Comprehensive evaluation with temporal splits"""
        print("\n📊 TEMPORAL MODEL EVALUATION")
        print("=" * 60)
        
        # Training performance
        train_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)
        print(f"🏋️ TRAINING SET:")
        print(f"   Accuracy: {train_accuracy:.3f}")
        print(f"   Samples: {len(y_train)}, Substitutions: {np.sum(y_train)}")
        
        # Validation performance (if available)
        if X_val is not None and y_val is not None and len(y_val) > 0:
            val_pred = self.model.predict(X_val)
            val_accuracy = accuracy_score(y_val, val_pred)
            print(f"\n📊 VALIDATION SET:")
            print(f"   Accuracy: {val_accuracy:.3f}")
            print(f"   Samples: {len(y_val)}, Substitutions: {np.sum(y_val)}")
            
            # FIXED: Only run cross-validation if we have enough samples
            if len(y_val) >= 5:
                cv_scores = cross_val_score(self.model, X_val, y_val, cv=min(5, len(y_val)), scoring='accuracy')
                print(f"   Cross-val: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
            else:
                print(f"   Cross-val: Not enough samples ({len(y_val)}) for cross-validation")
        
        # Test performance (if available)
        if X_test is not None and y_test is not None and len(y_test) > 0:
            test_pred = self.model.predict(X_test)
            test_accuracy = accuracy_score(y_test, test_pred)
            print(f"\n🧪 TEST SET:")
            print(f"   Accuracy: {test_accuracy:.3f}")
            print(f"   Samples: {len(y_test)}, Substitutions: {np.sum(y_test)}")
            
            # Detailed classification report for test set
            print(f"\n📈 TEST SET CLASSIFICATION REPORT:")
            print(classification_report(y_test, test_pred, target_names=['No Sub', 'Substitute']))
            
            # Confusion matrix
            cm = confusion_matrix(y_test, test_pred)
            print(f"🎯 TEST SET CONFUSION MATRIX:")
            print(f"   True Negatives: {cm[0,0]} | False Positives: {cm[0,1]}")
            print(f"   False Negatives: {cm[1,0]} | True Positives: {cm[1,1]}")
        
        # Feature importance
        if self.model is not None:
            print(f"\n🔍 FEATURE IMPORTANCE:")
            importances = self.model.feature_importances_
            for i, (feature, importance) in enumerate(zip(self.feature_names, importances)):
                print(f"   {i+1}. {feature}: {importance:.3f}")
    
    def real_time_predict(self, current_features):
        """Make real-time substitution prediction"""
        if self.model is None:
            return {'error': 'Model not trained'}
        
        features_scaled = self.scaler.transform([current_features])
        substitution_prob = self.model.predict_proba(features_scaled)[0, 1]
        
        if substitution_prob > 0.7:
            recommendation = "🚨 IMMEDIATE SUBSTITUTION"
            alert_level = "HIGH"
        elif substitution_prob > 0.5:
            recommendation = "⚠️ CONSIDER SUBSTITUTION" 
            alert_level = "MEDIUM"
        elif substitution_prob > 0.3:
            recommendation = "📊 MONITOR CLOSELY"
            alert_level = "LOW"
        else:
            recommendation = "✅ PLAYER OK"
            alert_level = "NONE"
        
        return {
            'substitution_probability': float(substitution_prob),
            'recommendation': recommendation,
            'alert_level': alert_level,
            'confidence': float(substitution_prob)
        }

# Main execution
if __name__ == "__main__":
    # Define your data directories
    ROOT_DIRS = [
        r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamA-2020',
        r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamB-2020'
    ]
    
    # Initialize ML system
    ml_system = RealTimeSubstitutionML()
    
    # Train with temporal splitting
    model = ml_system.train_model_with_temporal_split(ROOT_DIRS)
    
    if model:
        # Test with realistic features
        print(f"\n🎯 REAL-TIME PREDICTION EXAMPLES:")
        print("=" * 50)
        
        # Example 1: Player performing well
        good_performance = [0.10, 0.15, 6.5, 0.65, 0.95, -0.05, 0.92, 0.10]
        pred1 = ml_system.real_time_predict(good_performance)
        print(f"📊 Good Performance:")
        print(f"   Probability: {pred1['substitution_probability']:.1%}")
        print(f"   Recommendation: {pred1['recommendation']}")
        
        # Example 2: Player needing substitution
        poor_performance = [0.35, 0.42, 8.2, 0.75, 0.85, 0.25, 0.65, 0.05]
        pred2 = ml_system.real_time_predict(poor_performance)
        print(f"\n📊 Poor Performance:")
        print(f"   Probability: {pred2['substitution_probability']:.1%}")
        print(f"   Recommendation: {pred2['recommendation']}")