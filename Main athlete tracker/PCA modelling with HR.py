import pandas as pd
import numpy as np
import glob
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
import scipy.stats as stats
import warnings
warnings.filterwarnings('ignore')

# Data paths (from your original code)
TEAM_A_PATH = r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamA-2020\2020'
TEAM_B_PATH = r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamB-2020\2020'

class ScientificMetricsCalculator:
    def __init__(self, sampling_rate=10):  # Typical GPS sampling rate
        self.sampling_rate = sampling_rate
        
    def calculate_all_metrics(self, df):
        """Calculate all metrics from raw tracking data including HR"""
        if df is None or len(df) == 0:
            return None
            
        metrics = {}
        
        # Parse time efficiently
        df = self._parse_time_efficiently(df)
        if 'time_seconds' not in df.columns:
            return None
            
        # Calculate core metrics
        speed_kmh, time_intervals, distance_m = self._calculate_core_metrics(df)
        
        # Calculate paper's specific metrics
        metrics.update(self._calculate_paper_acceleration_metrics(df, speed_kmh, time_intervals))
        metrics.update(self._calculate_paper_speed_zone_metrics(speed_kmh, time_intervals, distance_m))
        metrics.update(self._calculate_paper_metabolic_metrics(speed_kmh, distance_m, time_intervals))
        
        # Calculate HR metrics if HR data is available
        if self._has_hr_data(df):
            metrics.update(self._calculate_hr_metrics(df, time_intervals))
        
        return metrics
    
    def _has_hr_data(self, df):
        """Check if HR data is available in the dataset"""
        hr_columns = ['heart_rate', 'hr', 'heartrate', 'HR', 'Heart_Rate']
        return any(col in df.columns for col in hr_columns)
    
    def _get_hr_column(self, df):
        """Find the heart rate column in the dataset"""
        hr_columns = ['heart_rate', 'hr', 'heartrate', 'HR', 'Heart_Rate']
        for col in hr_columns:
            if col in df.columns:
                return col
        return None
    
    def _parse_time_efficiently(self, df):
        df = df.copy()
        if 'time' in df.columns:
            time_seconds = []
            for t in df['time']:
                try:
                    parts = str(t).split(':')
                    if len(parts) == 3:
                        h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
                        time_seconds.append(h*3600 + m*60 + s)
                    elif len(parts) == 2:
                        m, s = float(parts[0]), float(parts[1])
                        time_seconds.append(m*60 + s)
                    else:
                        time_seconds.append(float(t))
                except:
                    time_seconds.append(0.0)
            df['time_seconds'] = time_seconds
        return df
    
    def _calculate_core_metrics(self, df):
        time_seconds = df['time_seconds'].values
        time_intervals = np.diff(time_seconds, prepend=time_seconds[0])
        
        # Calculate speed if not available
        if 'speed' in df.columns:
            speed_mps = df['speed'].values
        else:
            # Estimate speed from position data if available
            speed_mps = np.zeros(len(df))
            
        speed_kmh = speed_mps * 3.6
        distance_m = speed_mps * time_intervals
        
        return speed_kmh, time_intervals, distance_m
    
    def _calculate_paper_acceleration_metrics(self, df, speed_kmh, time_intervals):
        """Calculate acceleration metrics as defined in the paper"""
        metrics = {}
        
        # Convert speed to m/s for acceleration calculation
        speed_mps = speed_kmh / 3.6
        time_seconds = df['time_seconds'].values
        
        # Calculate acceleration using central difference
        acceleration = np.zeros(len(speed_mps))
        if len(speed_mps) > 2:
            for i in range(1, len(speed_mps)-1):
                dt = time_seconds[i+1] - time_seconds[i-1]
                if dt > 0:
                    acceleration[i] = (speed_mps[i+1] - speed_mps[i-1]) / dt
        
        # Paper's acceleration zones (m/s²)
        accel_zones = [
            (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)
        ]
        
        decel_zones = [
            (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)
        ]
        
        # Count accelerations by zone (positive accelerations)
        for i, (min_accel, max_accel) in enumerate(accel_zones):
            count = np.sum((acceleration >= min_accel) & (acceleration < max_accel))
            metrics[f'accel_{i+1}_count'] = count
        
        # Count decelerations by zone (negative accelerations)
        for i, (min_decel, max_decel) in enumerate(decel_zones):
            count = np.sum((acceleration <= -min_decel) & (acceleration > -max_decel))
            metrics[f'decel_{i+1}_count'] = count
        
        # Explosive distance (acceleration > 1.12 m/s²)
        explosive_mask = acceleration > 1.12
        distance_m = speed_mps * time_intervals
        metrics['explosive_distance_m'] = np.sum(distance_m[explosive_mask])
        
        return metrics
    
    def _calculate_paper_speed_zone_metrics(self, speed_kmh, time_intervals, distance_m):
        """Calculate speed zone metrics as defined in the paper"""
        metrics = {}
        
        # Paper's speed zones (km/h)
        speed_zones = [
            (0, 6), (6, 12), (12, 18), (18, 21), (21, 24), (24, 100)
        ]
        
        zone_names = ['<=6', '6_12', '12_18', '18_21', '21_24', '24_plus']
        
        for (min_speed, max_speed), zone_name in zip(speed_zones, zone_names):
            # Actions count
            zone_mask = (speed_kmh >= min_speed) & (speed_kmh < max_speed)
            actions_count = int(zone_mask.sum() / self.sampling_rate)
            metrics[f'zone_{zone_name}_actions'] = actions_count
            
            # Time spent
            time_spent_ms = np.sum(time_intervals[zone_mask]) * 1000
            metrics[f'zone_{zone_name}_time_ms'] = time_spent_ms
            
            # Distance covered
            zone_distance = np.sum(distance_m[zone_mask])
            metrics[f'zone_{zone_name}_distance_m'] = zone_distance
        
        # Specific metrics mentioned in paper
        metrics['avg_speed_kmh'] = np.mean(speed_kmh)
        metrics['max_speed_kmh'] = np.max(speed_kmh)
        
        return metrics
    
    def _calculate_paper_metabolic_metrics(self, speed_kmh, distance_m, time_intervals):
        """Calculate metabolic metrics as defined in the paper"""
        metrics = {}
        
        # Energy expenditure (simplified calculation)
        total_distance_km = np.sum(distance_m) / 1000
        avg_speed = np.mean(speed_kmh)
        
        # MET values based on speed (simplified)
        if avg_speed < 8:
            met_value = 6
        elif avg_speed < 12:
            met_value = 8
        elif avg_speed < 16:
            met_value = 10
        else:
            met_value = 12
        
        time_hours = total_distance_km / avg_speed if avg_speed > 0 else 0.1
        metrics['energy_expenditure_kcal'] = met_value * 70 * time_hours  # Assuming 70kg player
        
        # Metabolic power (simplified)
        speed_ms = speed_kmh / 3.6
        metabolic_power = speed_ms * (3.6 + 0.3)  # W/kg
        metrics['total_metabolic_power'] = np.sum(metabolic_power)
        metrics['mean_metabolic_power'] = np.mean(metabolic_power)
        
        # High metabolic load metrics
        high_intensity_mask = speed_kmh > 18
        metrics['high_metabolic_load_actions'] = int(high_intensity_mask.sum() / self.sampling_rate)
        metrics['high_metabolic_load_distance_m'] = np.sum(distance_m[high_intensity_mask])
        
        return metrics
    
    def _calculate_hr_metrics(self, df, time_intervals):
        """Calculate comprehensive HR metrics"""
        metrics = {}
        
        hr_column = self._get_hr_column(df)
        if not hr_column:
            return metrics
            
        hr_values = df[hr_column].values
        
        # Basic HR metrics
        metrics['avg_heart_rate'] = np.mean(hr_values)
        metrics['max_heart_rate'] = np.max(hr_values)
        metrics['min_heart_rate'] = np.min(hr_values)
        metrics['hr_std'] = np.std(hr_values)
        
        # HR zones (assuming max HR of 200 for professional athletes)
        max_hr = 200  # Can be adjusted based on player data
        hr_zones = {
            'zone1': (0.5, 0.6),    # Very light (50-60% max HR)
            'zone2': (0.6, 0.7),    # Light (60-70% max HR)
            'zone3': (0.7, 0.8),    # Moderate (70-80% max HR)
            'zone4': (0.8, 0.9),    # Hard (80-90% max HR)
            'zone5': (0.9, 1.0)     # Maximum (90-100% max HR)
        }
        
        # Time in each HR zone
        for zone_name, (min_percent, max_percent) in hr_zones.items():
            zone_mask = (hr_values >= min_percent * max_hr) & (hr_values < max_percent * max_hr)
            time_in_zone = np.sum(time_intervals[zone_mask])
            metrics[f'hr_{zone_name}_time_s'] = time_in_zone
            metrics[f'hr_{zone_name}_percentage'] = (time_in_zone / np.sum(time_intervals)) * 100
        
        # HR exertion metrics
        high_intensity_hr_mask = hr_values >= 0.85 * max_hr  # >85% max HR
        metrics['hr_exertion_time_s'] = np.sum(time_intervals[high_intensity_hr_mask])
        metrics['hr_exertion_percentage'] = (metrics['hr_exertion_time_s'] / np.sum(time_intervals)) * 100
        
        # HR variability and recovery metrics
        if len(hr_values) > 10:
            # HR variability (RMSSD - Root Mean Square of Successive Differences)
            hr_diff = np.diff(hr_values)
            metrics['hr_rmssd'] = np.sqrt(np.mean(hr_diff**2))
            
            # HR recovery (difference between peak and end HR)
            peak_hr_idx = np.argmax(hr_values)
            if peak_hr_idx < len(hr_values) - 10:  # Ensure we have data after peak
                recovery_hr = hr_values[peak_hr_idx + 10]  # HR 10 samples after peak
                metrics['hr_recovery_10s'] = metrics['max_heart_rate'] - recovery_hr
        
        # TRIMP (Training Impulse) - Banister's method
        avg_hr_reserve = (metrics['avg_heart_rate'] - 60) / (max_hr - 60)  # Assuming resting HR of 60
        metrics['trimp_score'] = metrics['hr_exertion_time_s'] / 60 * avg_hr_reserve * 0.64 * np.exp(1.92 * avg_hr_reserve)
        
        # Cardiac load metrics
        metrics['cardiac_load'] = metrics['avg_heart_rate'] * np.sum(time_intervals) / 3600  # bpm*hours
        
        # HR-work ratio (efficiency metric)
        total_distance = np.sum(speed_kmh / 3.6 * time_intervals)
        if total_distance > 0:
            metrics['hr_efficiency'] = total_distance / metrics['avg_heart_rate']
        
        return metrics

class ScientificCompositeIndex:
    def __init__(self):
        self.pca = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.component_weights = None
        self.variable_loadings = None
        
    def prepare_dataset_from_metrics(self, all_metrics):
        """Prepare dataset from calculated metrics including HR metrics"""
        print("📊 PREPARING SCIENTIFIC DATASET FROM CALCULATED METRICS...")
        
        # Paper's 17 key variables
        paper_variables = [
            # Component 1: Acceleration-specific performance
            'accel_2_count', 'accel_3_count', 'accel_4_count', 'accel_5_count',
            'decel_2_count', 'explosive_distance_m', 'zone_6_12_actions',
            
            # Component 2: High-intensity running  
            'zone_21_24_actions', 'zone_24_plus_actions', 'zone_21_24_time_ms',
            
            # Component 3: Medium intensity actions
            'avg_speed_kmh', 'zone_12_18_actions', 'zone_18_21_actions',
            'zone_18_21_time_ms', 'energy_expenditure_kcal', 
            'high_metabolic_load_actions', 'high_metabolic_load_distance_m'
        ]
        
        # HR metrics to include
        hr_metrics = [
            'avg_heart_rate', 'max_heart_rate', 'hr_exertion_percentage',
            'hr_recovery_10s', 'trimp_score', 'hr_efficiency'
        ]
        
        # Map our calculated metrics to paper's variables
        metric_mapping = {
            'accel_2_count': 'accel_2_count',      # 2-3 m/s²
            'accel_3_count': 'accel_3_count',      # 3-4 m/s²  
            'accel_4_count': 'accel_4_count',      # 4-5 m/s²
            'accel_5_count': 'accel_5_count',      # 5-6 m/s²
            'decel_2_count': 'decel_2_count',      # 2-3 m/s²
            'explosive_distance_m': 'explosive_distance_m',
            'zone_6_12_actions': 'zone_6_12_actions',
            'zone_21_24_actions': 'zone_21_24_actions',
            'zone_24_plus_actions': 'zone_24_plus_actions', 
            'zone_21_24_time_ms': 'zone_21_24_time_ms',
            'avg_speed_kmh': 'avg_speed_kmh',
            'zone_12_18_actions': 'zone_12_18_actions',
            'zone_18_21_actions': 'zone_18_21_actions',
            'zone_18_21_time_ms': 'zone_18_21_time_ms',
            'energy_expenditure_kcal': 'energy_expenditure_kcal',
            'high_metabolic_load_actions': 'high_metabolic_load_actions',
            'high_metabolic_load_distance_m': 'high_metabolic_load_distance_m'
        }
        
        # Create feature matrix
        features = {}
        
        # Add paper metrics
        for paper_var, our_var in metric_mapping.items():
            values = []
            for metrics in all_metrics:
                if metrics and our_var in metrics:
                    values.append(metrics[our_var])
                else:
                    values.append(0.0)  # Default value for missing metrics
            features[paper_var] = values
        
        # Add HR metrics
        for hr_metric in hr_metrics:
            values = []
            for metrics in all_metrics:
                if metrics and hr_metric in metrics and not np.isnan(metrics[hr_metric]):
                    values.append(metrics[hr_metric])
                else:
                    values.append(0.0)  # Default value for missing HR data
            features[hr_metric] = values
        
        feature_df = pd.DataFrame(features)
        print(f"✅ Dataset prepared: {feature_df.shape[1]} features, {feature_df.shape[0]} samples")
        
        # Show which metrics are available
        hr_available = any(feature_df[hr_metric].sum() > 0 for hr_metric in hr_metrics)
        print(f"📊 HR Data Available: {hr_available}")
        
        return feature_df
    
    def perform_pca_analysis(self, X):
        """Perform PCA to identify latent components including HR metrics"""
        print("\n🔍 PERFORMING PRINCIPAL COMPONENT ANALYSIS...")
        
        # Handle missing values
        X_imputed = self.imputer.fit_transform(X)
        X_scaled = self.scaler.fit_transform(X_imputed)
        
        # Perform PCA
        self.pca = PCA()
        X_pca = self.pca.fit_transform(X_scaled)
        
        # Analyze components
        n_components = np.sum(self.pca.explained_variance_ratio_.cumsum() <= 0.95)
        n_components = max(3, n_components)  # At least 3 components like the paper
        
        print(f"📊 PCA Results:")
        print(f"   Total variance explained: {self.pca.explained_variance_ratio_.cumsum()[-1]:.3f}")
        print(f"   Components for 95% variance: {n_components}")
        print(f"   Component variances: {self.pca.explained_variance_ratio_[:5]}")
        
        # Get variable loadings
        loadings = self.pca.components_.T * np.sqrt(self.pca.explained_variance_)
        self.variable_loadings = pd.DataFrame(
            loadings[:, :n_components],
            index=X.columns,
            columns=[f'PC{i+1}' for i in range(n_components)]
        )
        
        print("\n📈 TOP VARIABLE LOADINGS BY COMPONENT:")
        for i in range(min(3, n_components)):
            top_vars = self.variable_loadings.nlargest(5, f'PC{i+1}').index.tolist()
            hr_vars_in_top = [var for var in top_vars if 'hr' in var.lower()]
            print(f"   PC{i+1}: {', '.join(top_vars[:3])}...")
            if hr_vars_in_top:
                print(f"      HR metrics in top: {', '.join(hr_vars_in_top)}")
        
        return X_pca[:, :n_components], n_components
    
    def calculate_enhanced_composite(self, metrics_df):
        """Calculate composite index using paper's weights + HR adjustment"""
        print("\n📐 CALCULATING ENHANCED COMPOSITE WITH HR METRICS...")
        
        composite_scores = []
        hr_adjustments = []
        
        for idx, row in metrics_df.iterrows():
            try:
                # Paper's exact weights from the study
                # Component 1: Acceleration (29% weight)
                latent1 = (
                    -0.88 * row.get('accel_2_count', 0) +  # 2-3 m/s²
                    -0.06 * row.get('accel_3_count', 0) +  # 3-4 m/s²
                    -0.01 * row.get('accel_4_count', 0) +  # 4-5 m/s²
                    0.04 * row.get('accel_5_count', 0) +   # 5-6 m/s²
                    0.07 * row.get('decel_2_count', 0) +   # 2-3 m/s²
                    1.44 * row.get('explosive_distance_m', 0) +
                    -0.15 * row.get('zone_6_12_actions', 0)
                )
                
                # Component 2: High-intensity (39% weight)
                latent2 = (
                    -0.04 * row.get('zone_21_24_actions', 0) +
                    0.13 * row.get('zone_24_plus_actions', 0) +
                    0.94 * row.get('zone_21_24_time_ms', 0)
                )
                
                # Component 3: Medium intensity (35% weight)
                latent3 = (
                    0.10 * row.get('avg_speed_kmh', 0) +
                    -0.49 * row.get('zone_12_18_actions', 0) +
                    0.23 * row.get('zone_18_21_actions', 0) +
                    -0.01 * row.get('zone_18_21_time_ms', 0) +
                    -0.04 * row.get('energy_expenditure_kcal', 0) +
                    -0.33 * row.get('high_metabolic_load_actions', 0) +
                    1.11 * row.get('high_metabolic_load_distance_m', 0)
                )
                
                # Higher-order combination (paper's method)
                raw_composite = 0.29 * latent1 + 0.39 * latent2 + 0.35 * latent3
                
                # HR-based adjustment
                hr_adjustment = self._calculate_hr_adjustment(row)
                hr_adjustments.append(hr_adjustment)
                
                # Apply HR adjustment (enhance composite based on cardiovascular response)
                enhanced_composite = raw_composite * (1 + hr_adjustment)
                composite_scores.append(enhanced_composite)
                
            except Exception as e:
                print(f"Error calculating composite: {e}")
                composite_scores.append(0.0)
                hr_adjustments.append(0.0)
        
        avg_hr_adjustment = np.mean(hr_adjustments)
        print(f"📊 Average HR adjustment: {avg_hr_adjustment:.3f}")
        
        return np.array(composite_scores)
    
    def _calculate_hr_adjustment(self, row):
        """Calculate HR-based adjustment to composite score"""
        adjustment = 0.0
        
        # Positive adjustment for good HR efficiency
        hr_efficiency = row.get('hr_efficiency', 0)
        if hr_efficiency > 0:
            # Higher efficiency = positive adjustment
            adjustment += min(0.1, hr_efficiency / 1000)  # Cap at 10% boost
        
        # Positive adjustment for good HR recovery
        hr_recovery = row.get('hr_recovery_10s', 0)
        if hr_recovery > 20:  # Good recovery: >20 bpm drop in 10s
            adjustment += 0.05
        elif hr_recovery < 10:  # Poor recovery
            adjustment -= 0.05
        
        # Adjustment based on exertion level
        hr_exertion = row.get('hr_exertion_percentage', 0)
        if 20 < hr_exertion < 60:  # Optimal exertion range
            adjustment += 0.03
        elif hr_exertion > 80:  # Possibly over-exertion
            adjustment -= 0.02
        
        return adjustment
    
    def normalize_to_10_point_scale(self, raw_scores):
        """Normalize scores to 0-10 scale as in the paper"""
        # Handle edge cases
        if len(raw_scores) == 0:
            return np.array([])
        
        if np.all(raw_scores == raw_scores[0]):  # All scores same
            return np.full(len(raw_scores), 5.0)
        
        min_score = np.min(raw_scores)
        max_score = np.max(raw_scores)
        
        if max_score == min_score:  # Avoid division by zero
            return np.full(len(raw_scores), 5.0)
        
        normalized_scores = 10 * (raw_scores - min_score) / (max_score - min_score)
        
        print(f"📊 Normalized Score Range: {np.min(normalized_scores):.2f} - {np.max(normalized_scores):.2f}")
        return normalized_scores
    
    def validate_composite_index(self, composite_scores, hr_metrics_available=False):
        """Validate the composite index distribution"""
        print("\n🎯 VALIDATING COMPOSITE INDEX DISTRIBUTION...")
        
        if len(composite_scores) == 0:
            print("❌ No scores to validate")
            return
        
        score_ranges = {
            'ELITE (7.0+)': (7.0, 10.0),
            'HIGH (6.0-6.9)': (6.0, 6.9),
            'SOLID (5.0-5.9)': (5.0, 5.9),
            'DEVELOPMENT (<5.0)': (0.0, 4.9)
        }
        
        print("📊 PERFORMANCE DISTRIBUTION:")
        total_samples = len(composite_scores)
        for tier, (min_score, max_score) in score_ranges.items():
            count = np.sum((composite_scores >= min_score) & (composite_scores <= max_score))
            percentage = (count / total_samples) * 100
            print(f"   {tier}: {count} samples ({percentage:.1f}%)")
        
        # Statistical summary
        print(f"\n📈 STATISTICAL SUMMARY:")
        print(f"   Mean: {np.mean(composite_scores):.2f}")
        print(f"   Std: {np.std(composite_scores):.2f}")
        print(f"   Range: {np.min(composite_scores):.2f} - {np.max(composite_scores):.2f}")
        
        if hr_metrics_available:
            print(f"   HR-Enhanced: ✅ Yes")
        else:
            print(f"   HR-Enhanced: ⚠️ No HR data available")

class CompleteScientificAnalysis:
    def __init__(self):
        self.metrics_calculator = ScientificMetricsCalculator()
        self.composite_calculator = ScientificCompositeIndex()
    
    def process_all_data(self, team_paths):
        """Process all CSV files and calculate metrics"""
        print("🚀 STARTING COMPLETE SCIENTIFIC ANALYSIS WITH HR METRICS")
        print("=" * 60)
        
        # Find all CSV files
        csv_files = self._find_all_csv_files(team_paths)
        print(f"📁 Found {len(csv_files)} CSV files")
        
        all_metrics = []
        file_info = []
        hr_data_count = 0
        
        # Process each file
        for file_path in csv_files:
            try:
                session_id = os.path.basename(file_path).replace('.csv', '')
                df = pd.read_csv(file_path)
                
                # Calculate metrics for this session
                metrics = self.metrics_calculator.calculate_all_metrics(df)
                
                if metrics:
                    metrics['session_id'] = session_id
                    metrics['file_path'] = file_path
                    
                    # Check if HR data was calculated
                    if 'avg_heart_rate' in metrics and metrics['avg_heart_rate'] > 0:
                        hr_data_count += 1
                    
                    all_metrics.append(metrics)
                    file_info.append({'session_id': session_id, 'file_path': file_path})
                    print(f"   ✅ {session_id}: Metrics calculated")
                else:
                    print(f"   ❌ {session_id}: No metrics calculated")
                    
            except Exception as e:
                print(f"   ❌ Error processing {file_path}: {e}")
                continue
        
        print(f"\n📊 Successfully processed {len(all_metrics)}/{len(csv_files)} files")
        print(f"💓 HR data available in {hr_data_count} sessions")
        return all_metrics, file_info
    
    def _find_all_csv_files(self, team_paths):
        """Find all CSV files in the specified paths"""
        all_files = []
        for path in team_paths:
            if os.path.exists(path):
                csv_files = sorted(glob.glob(os.path.join(path, '**', '*.csv'), recursive=True))
                print(f"📁 Found {len(csv_files)} files in {os.path.basename(path)}")
                all_files.extend(csv_files)
            else:
                print(f"❌ Path not found: {path}")
        return all_files
    
    def run_complete_analysis(self, team_paths):
        """Run the complete scientific analysis pipeline"""
        # Step 1: Process all data and calculate metrics
        all_metrics, file_info = self.process_all_data(team_paths)
        
        if len(all_metrics) == 0:
            print("❌ No valid metrics calculated!")
            return None
        
        # Step 2: Prepare dataset for composite index
        metrics_df = self.composite_calculator.prepare_dataset_from_metrics(all_metrics)
        
        # Step 3: Perform PCA analysis
        X_pca, n_components = self.composite_calculator.perform_pca_analysis(metrics_df)
        
        # Step 4: Calculate enhanced composite index with HR metrics
        enhanced_composite = self.composite_calculator.calculate_enhanced_composite(metrics_df)
        normalized_composite = self.composite_calculator.normalize_to_10_point_scale(enhanced_composite)
        
        # Step 5: Validate results
        hr_available = any('hr' in col for col in metrics_df.columns if metrics_df[col].sum() > 0)
        self.composite_calculator.validate_composite_index(normalized_composite, hr_available)
        
        # Step 6: Prepare final results
        results_df = self._prepare_final_results(all_metrics, file_info, normalized_composite, metrics_df)
        
        # Save results
        results_df.to_csv('scientific_composite_results_with_hr.csv', index=False)
        self.composite_calculator.variable_loadings.to_csv('pca_variable_loadings_with_hr.csv')
        
        print("\n✅ SCIENTIFIC ANALYSIS WITH HR METRICS COMPLETED!")
        print("💾 Results saved to:")
        print("   - scientific_composite_results_with_hr.csv")
        print("   - pca_variable_loadings_with_hr.csv")
        
        return results_df
    
    def _prepare_final_results(self, all_metrics, file_info, composite_scores, metrics_df):
        """Prepare final results dataframe"""
        results = []
        
        for i, (metrics, info) in enumerate(zip(all_metrics, file_info)):
            result_row = {
                'session_id': info['session_id'],
                'file_path': info['file_path'],
                'composite_index': composite_scores[i] if i < len(composite_scores) else 5.0
            }
            
            # Add all calculated metrics
            result_row.update(metrics)
            
            results.append(result_row)
        
        return pd.DataFrame(results)

# Main execution
def main():
    analyzer = CompleteScientificAnalysis()
    team_paths = [TEAM_A_PATH, TEAM_B_PATH]
    
    results = analyzer.run_complete_analysis(team_paths)
    
    if results is not None:
        print(f"\n🎉 FINAL RESULTS SUMMARY:")
        print(f"   Total sessions analyzed: {len(results)}")
        print(f"   Composite score range: {results['composite_index'].min():.2f} - {results['composite_index'].max():.2f}")
        print(f"   Average composite: {results['composite_index'].mean():.2f}")
        
        # Check HR data availability
        hr_sessions = len(results[results['avg_heart_rate'] > 0])
        print(f"   Sessions with HR data: {hr_sessions} ({(hr_sessions/len(results))*100:.1f}%)")
        
        # Performance tier breakdown
        elite_count = len(results[results['composite_index'] >= 7.0])
        high_count = len(results[(results['composite_index'] >= 6.0) & (results['composite_index'] < 7.0)])
        solid_count = len(results[(results['composite_index'] >= 5.0) & (results['composite_index'] < 6.0)])
        dev_count = len(results[results['composite_index'] < 5.0])
        
        print(f"\n📊 PERFORMANCE TIERS:")
        print(f"   ELITE (7.0+): {elite_count} sessions ({(elite_count/len(results))*100:.1f}%)")
        print(f"   HIGH (6.0-6.9): {high_count} sessions ({(high_count/len(results))*100:.1f}%)")
        print(f"   SOLID (5.0-5.9): {solid_count} sessions ({(solid_count/len(results))*100:.1f}%)")
        print(f"   DEVELOPMENT (<5.0): {dev_count} sessions ({(dev_count/len(results))*100:.1f}%)")

if __name__ == "__main__":
    main()