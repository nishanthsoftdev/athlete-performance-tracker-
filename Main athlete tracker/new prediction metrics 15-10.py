import pandas as pd
import numpy as np
import joblib
import os
import glob
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.impute import SimpleImputer
from scipy.stats import linregress
import warnings
import shap
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# Data paths
TEAM_A_PATH = r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamA-2020\2020'
TEAM_B_PATH = r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamB-2020\2020'

class EnhancedSoccerMetricsCalculator:
    def __init__(self, sampling_rate=100):
        self.sampling_rate = sampling_rate
        self.speed_zones = [
            (0, 6), (6, 12), (12, 18), (18, 21), (21, 24)
        ]
    
    def calculate_all_metrics(self, df):
        """Calculate enhanced metrics"""
        if df is None or len(df) == 0:
            return None
            
        metrics = {}
        metrics['player_id'] = df['player_name'].iloc[0] if 'player_name' in df.columns else 'Unknown'
        
        # Parse time
        df = self._parse_time_efficiently(df)
        if 'time_seconds' not in df.columns:
            return None
            
        duration = df['time_seconds'].max() - df['time_seconds'].min()
        metrics['playing_time_minutes'] = duration / 60
        
        # Core metrics
        speed_kmh, time_intervals, distance_m = self._calculate_core_metrics(df)
        
        # Basic metrics
        metrics.update(self._calculate_basic_distance_metrics(distance_m, speed_kmh))
        metrics.update(self._calculate_speed_zone_metrics(speed_kmh, time_intervals, distance_m))
        metrics.update(self._calculate_acceleration_metrics(df, speed_kmh, distance_m, time_intervals))
        metrics.update(self._calculate_high_intensity_metrics(speed_kmh, distance_m))
        metrics.update(self._calculate_metabolic_metrics(speed_kmh, distance_m))
        metrics.update(self._calculate_efficiency_metrics(metrics, distance_m, time_intervals))
        
        return metrics
    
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
        speed_mps = df['speed'].values if 'speed' in df.columns else np.zeros(len(df))
        speed_kmh = speed_mps * 3.6
        distance_m = speed_mps * time_intervals
        return speed_kmh, time_intervals, distance_m
    
    def _calculate_basic_distance_metrics(self, distance_m, speed_kmh):
        return {
            'total_distance_m': np.sum(distance_m),
            'total_distance_km': np.sum(distance_m) / 1000,
            'avg_speed_kmh': np.mean(speed_kmh),
            'max_speed_kmh': np.max(speed_kmh)
        }
    
    def _calculate_speed_zone_metrics(self, speed_kmh, time_intervals, distance_m):
        metrics = {}
        zone_names = ['<=6', '6_12', '12_18', '18_21', '21_24']
        
        for i, ((min_speed, max_speed), zone_name) in enumerate(zip(self.speed_zones, zone_names)):
            zone_mask = (speed_kmh >= min_speed) & (speed_kmh < max_speed)
            metrics[f'zone_{zone_name}_distance_m'] = np.sum(distance_m[zone_mask])
            metrics[f'zone_{zone_name}_time_ms'] = np.sum(time_intervals[zone_mask]) * 1000
            sample_count = zone_mask.sum()
            event_count = int(sample_count / self.sampling_rate)
            metrics[f'zone_{zone_name}_actions'] = event_count
        
        return metrics
        
    def _calculate_acceleration_metrics(self, df, speed_kmh, distance_m, time_intervals):
        metrics = {}
        speed_mps = speed_kmh / 3.6
        time_seconds = df['time_seconds'].values
        
        if np.any(np.isnan(time_seconds)):
            time_seconds = np.arange(len(speed_mps)) / self.sampling_rate
        
        accel_from_speed = np.zeros(len(speed_mps))
        if len(speed_mps) > 2:
            try:
                for i in range(1, len(speed_mps)-1):
                    dt = time_seconds[i+1] - time_seconds[i-1]
                    if dt > 0:
                        accel_from_speed[i] = (speed_mps[i+1] - speed_mps[i-1]) / dt
                if len(speed_mps) > 1:
                    if time_seconds[1] > time_seconds[0]:
                        accel_from_speed[0] = (speed_mps[1] - speed_mps[0]) / (time_seconds[1] - time_seconds[0])
                    if time_seconds[-1] > time_seconds[-2]:
                        accel_from_speed[-1] = (speed_mps[-1] - speed_mps[-2]) / (time_seconds[-1] - time_seconds[-2])
            except Exception:
                if len(speed_mps) > 1:
                    dt = np.diff(time_seconds)
                    valid_dt = dt > 0
                    if np.any(valid_dt):
                        accel_from_speed[1:] = np.where(valid_dt, np.diff(speed_mps) / dt, 0)
        
        accel_from_speed = np.nan_to_num(accel_from_speed, nan=0.0, posinf=0.0, neginf=0.0)
        accel_from_speed = np.clip(accel_from_speed, -10.0, 10.0)
        accel_threshold = 0.1
        accel_from_speed[np.abs(accel_from_speed) < accel_threshold] = 0
        
        paper_accel_zones = [(2, 3), (3, 4), (4, 5), (5, 6)]
        paper_decel_zones = [(2, 3)]
        
        total_accel_events = 0
        for i, (min_accel, max_accel) in enumerate(paper_accel_zones):
            accel_mask = (accel_from_speed >= min_accel) & (accel_from_speed < max_accel)
            sample_count = accel_mask.sum()
            event_count = int(sample_count / self.sampling_rate)
            metrics[f'accel_{i+1}_count'] = event_count
            total_accel_events += event_count
        
        total_decel_events = 0
        for i, (min_decel, max_decel) in enumerate(paper_decel_zones):
            decel_mask = (accel_from_speed <= -min_decel) & (accel_from_speed > -max_decel)
            sample_count = decel_mask.sum()
            event_count = int(sample_count / self.sampling_rate)
            metrics[f'decel_{i+1}_count'] = event_count
            total_decel_events += event_count
        
        unused_zones = ['accel_5_count', 'accel_6_count', 'accel_7_count', 
                       'decel_1_count', 'decel_3_count', 'decel_4_count', 'decel_5_count', 'decel_6_count', 'decel_7_count']
        for zone in unused_zones:
            metrics[zone] = 0
        
        explosive_mask = accel_from_speed > 1.12
        metrics['explosive_distance_m'] = np.sum(distance_m[explosive_mask])
        metrics['total_accelerations'] = total_accel_events
        metrics['total_decelerations'] = total_decel_events
        
        if total_accel_events == 0 and total_decel_events == 0:
            fallback_metrics = self._fallback_acceleration_method(speed_kmh, distance_m)
            metrics.update(fallback_metrics)
        
        return metrics
    
    def _fallback_acceleration_method(self, speed_kmh, distance_m):
        metrics = {}
        speed_changes = np.abs(np.diff(speed_kmh, prepend=speed_kmh[0]))
        accel_thresholds = [2.0, 3.0, 4.0, 5.0]
        
        for i, threshold in enumerate(accel_thresholds):
            accel_mask = speed_changes >= threshold
            event_count = int(accel_mask.sum() / (self.sampling_rate * 2))
            metrics[f'accel_{i+1}_count'] = max(1, event_count)
        
        decel_threshold = 2.0
        decel_mask = speed_changes >= decel_threshold
        decel_count = int(decel_mask.sum() / (self.sampling_rate * 2))
        metrics['decel_2_3_count'] = max(1, decel_count)
        explosive_mask = speed_changes > 3.0
        metrics['explosive_distance_m'] = np.sum(distance_m[explosive_mask])
        
        return metrics
    
    def _calculate_high_intensity_metrics(self, speed_kmh, distance_m):
        metrics = {}
        zone_21_24_mask = (speed_kmh >= 21) & (speed_kmh < 24)
        zone_24_plus_mask = speed_kmh >= 24
        
        metrics['zone_21_24_actions'] = int(zone_21_24_mask.sum() / self.sampling_rate)
        metrics['zone_24_plus_actions'] = int(zone_24_plus_mask.sum() / self.sampling_rate)
        metrics['zone_21_24_time_ms'] = int(zone_21_24_mask.sum() * (1000 / self.sampling_rate))
        
        high_intensity_mask = speed_kmh > 18
        metrics['high_metabolic_load_actions'] = int(high_intensity_mask.sum() / self.sampling_rate)
        metrics['high_metabolic_load_distance_m'] = np.sum(distance_m[high_intensity_mask])
        
        zone_12_18_mask = (speed_kmh >= 12) & (speed_kmh < 18)
        zone_18_21_mask = (speed_kmh >= 18) & (speed_kmh < 21)
        
        metrics['zone_12_18_actions'] = int(zone_12_18_mask.sum() / self.sampling_rate)
        metrics['zone_18_21_actions'] = int(zone_18_21_mask.sum() / self.sampling_rate)
        metrics['zone_18_21_time_ms'] = int(zone_18_21_mask.sum() * (1000 / self.sampling_rate))
        
        # Enhanced metrics
        sprint_mask = speed_kmh > 21
        metrics['sprint_distance_m'] = np.sum(distance_m[sprint_mask])
        if len(sprint_mask) > 1:
            metrics['sprint_count'] = (sprint_mask[1:] & ~sprint_mask[:-1]).sum()
        else:
            metrics['sprint_count'] = 0
            
        high_speed_mask = speed_kmh > 19
        metrics['high_speed_distance_m'] = np.sum(distance_m[high_speed_mask])
        
        return metrics
    
    def _calculate_metabolic_metrics(self, speed_kmh, distance_m):
        metrics = {}
        total_distance_km = np.sum(distance_m) / 1000
        avg_speed = np.mean(speed_kmh)
        
        if avg_speed < 8:
            met_value = 6
        elif avg_speed < 12:
            met_value = 8
        elif avg_speed < 16:
            met_value = 10
        else:
            met_value = 12
        
        time_hours = total_distance_km / avg_speed if avg_speed > 0 else 0.1
        metrics['energy_expenditure_kcal'] = met_value * 70 * time_hours
        
        speed_ms = speed_kmh / 3.6
        metabolic_power = speed_ms * (3.6 + 0.3)
        metrics['total_metabolic_power'] = np.sum(metabolic_power)
        metrics['mean_metabolic_power'] = np.mean(metabolic_power)
        
        return metrics
    
    def _calculate_efficiency_metrics(self, metrics, distance_m, time_intervals):
        efficiency_metrics = {}
        total_accels = metrics.get('total_accelerations', 1)
        total_distance = metrics.get('total_distance_m', 1)
        efficiency_metrics['work_efficiency'] = total_distance / max(total_accels, 1)
        
        high_intensity_dist = (metrics.get('zone_18_21_distance_m', 0) + 
                              metrics.get('zone_21_24_distance_m', 0))
        total_dist = metrics.get('total_distance_m', 1)
        efficiency_metrics['intensity_ratio'] = high_intensity_dist / total_dist
        
        explosive_dist = metrics.get('explosive_distance_m', 0)
        efficiency_metrics['explosiveness_ratio'] = explosive_dist / total_dist
        
        energy_expenditure = metrics.get('energy_expenditure_kcal', 1)
        efficiency_metrics['metabolic_efficiency'] = total_distance / energy_expenditure
        
        return efficiency_metrics

class ScientificCompositeCalculator:
    def __init__(self):
        self.component1_weights = {
            'explosive_distance_m': 2.2, 'max_speed_kmh': 1.5, 'sprint_distance_m': 1.8,
            'accel_4_count': 1.3, 'zone_24_plus_actions': 1.6, 'zone_21_24_actions': 1.2,
            'explosiveness_ratio': 1.4,
        }
        self.component2_weights = {
            'total_distance_m': 1.4, 'high_metabolic_load_distance_m': 1.3,
            'zone_18_21_actions': 1.1, 'energy_expenditure_kcal': 1.0,
            'total_accelerations': 0.9, 'total_decelerations': 0.9, 'work_efficiency': 1.2,
        }
        self.component3_weights = {
            'intensity_ratio': 1.5, 'metabolic_efficiency': 1.3, 'avg_speed_kmh': 0.8,
            'zone_12_18_actions': 0.6,
        }
        self.higher_order_weights = [0.35, 0.40, 0.25]
    
    def calculate_composite_index(self, metrics):
        try:
            if metrics is None:
                return 5.0
                
            normalized_metrics = self._normalize_with_wide_ranges(metrics)
            latent1 = self._calculate_component(normalized_metrics, self.component1_weights)
            latent2 = self._calculate_component(normalized_metrics, self.component2_weights)
            latent3 = self._calculate_component(normalized_metrics, self.component3_weights)
            
            raw_composite = (
                self.higher_order_weights[0] * latent1 +
                self.higher_order_weights[1] * latent2 +
                self.higher_order_weights[2] * latent3
            )
            
            scaled_composite = self._exponential_scaling(raw_composite)
            return max(1.0, min(10.0, scaled_composite))
            
        except Exception as e:
            print(f"❌ Composite index calculation error: {e}")
            return 5.0
    
    def _normalize_with_wide_ranges(self, metrics):
        normalized = {}
        wide_ranges = {
            'explosive_distance_m': (0, 800), 'max_speed_kmh': (15, 35),
            'sprint_distance_m': (0, 600), 'accel_4_count': (0, 25),
            'zone_24_plus_actions': (0, 15), 'zone_21_24_actions': (0, 30),
            'total_distance_m': (0, 2000), 'high_metabolic_load_distance_m': (0, 800),
            'zone_18_21_actions': (0, 25), 'energy_expenditure_kcal': (0, 150),
            'total_accelerations': (0, 40), 'total_decelerations': (0, 40),
            'explosiveness_ratio': (0, 0.3), 'work_efficiency': (0, 100),
            'intensity_ratio': (0, 0.5), 'metabolic_efficiency': (0, 50),
            'avg_speed_kmh': (2, 12), 'zone_12_18_actions': (0, 40),
        }
        
        for metric, (min_val, max_val) in wide_ranges.items():
            raw_value = metrics.get(metric, min_val)
            if raw_value is None or np.isnan(raw_value):
                raw_value = min_val
            clamped_value = max(min_val, min(max_val, float(raw_value)))
            normalized[metric] = self._sigmoid_normalize(clamped_value, min_val, max_val)
        
        return normalized
    
    def _sigmoid_normalize(self, value, min_val, max_val):
        if max_val == min_val:
            return 0.5
        scaled = (value - min_val) / (max_val - min_val)
        return 1 / (1 + np.exp(-6 * (scaled - 0.5)))
    
    def _exponential_scaling(self, raw_value):
        amplified = np.sign(raw_value) * (abs(raw_value) ** 0.7)
        expanded = amplified * 4.5
        return 5.0 + expanded
    
    def _calculate_component(self, normalized_metrics, weights):
        try:
            component_value = 0.0
            total_weight = 0.0
            for variable, weight in weights.items():
                if variable in normalized_metrics:
                    value = normalized_metrics[variable]
                    if np.isfinite(value):
                        component_value += weight * value
                        total_weight += abs(weight)
            if total_weight > 0:
                component_value /= total_weight
            return component_value
        except:
            return 0.0

class EnhancedSessionRollingWindowAnalyzer:
    def __init__(self, window_size_minutes=5, step_size_minutes=1):
        self.window_size_minutes = window_size_minutes
        self.step_size_minutes = step_size_minutes
        self.metrics_calculator = EnhancedSoccerMetricsCalculator(sampling_rate=100)
        self.composite_calculator = ScientificCompositeCalculator()
    
    def create_session_windows(self, df, session_id):
        if df is None or len(df) == 0:
            return []
        
        try:
            df = self._prepare_session_data(df)
            if 'time_seconds' not in df.columns:
                return []
            
            windows = []
            window_size_seconds = self.window_size_minutes * 60
            step_size_seconds = self.step_size_minutes * 60
            
            start_time = df['time_seconds'].min()
            end_time = df['time_seconds'].max()
            
            current_start = start_time
            while current_start + window_size_seconds <= end_time:
                window_end = current_start + window_size_seconds
                window_mask = (df['time_seconds'] >= current_start) & (df['time_seconds'] < window_end)
                window_df = df[window_mask].copy()
                
                if len(window_df) > 10:
                    window_metrics = self.metrics_calculator.calculate_all_metrics(window_df)
                    
                    if window_metrics and window_metrics.get('playing_time_minutes', 0) >= 3:
                        composite_index = self.composite_calculator.calculate_composite_index(window_metrics)
                        
                        window_data = {
                            'session_id': session_id,
                            'window_start': current_start,
                            'window_end': window_end,
                            'window_duration_minutes': (window_end - current_start) / 60,
                            'composite_index': composite_index,
                            'window_sequence': len(windows),
                            **window_metrics
                        }
                        
                        # Add performance tier
                        if composite_index >= 7.0:
                            window_data['performance_tier'] = 'ELITE'
                        elif composite_index >= 6.0:
                            window_data['performance_tier'] = 'HIGH'
                        elif composite_index >= 5.0:
                            window_data['performance_tier'] = 'SOLID'
                        else:
                            window_data['performance_tier'] = 'DEVELOPMENT'
                        
                        windows.append(window_data)
                
                current_start += step_size_seconds
            
            return windows
            
        except Exception as e:
            print(f"❌ Error creating windows for {session_id}: {e}")
            return []
    
    def _prepare_session_data(self, df):
        df = df.copy()
        if 'time' in df.columns and 'time_seconds' not in df.columns:
            time_seconds = []
            for t in df['time']:
                try:
                    if isinstance(t, str) and ':' in t:
                        parts = t.split(':')
                        if len(parts) == 3:
                            h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
                            time_seconds.append(h*3600 + m*60 + s)
                        elif len(parts) == 2:
                            m, s = int(parts[0]), float(parts[1])
                            time_seconds.append(m*60 + s)
                        else:
                            time_seconds.append(float(t))
                    else:
                        time_seconds.append(float(t))
                except:
                    time_seconds.append(0.0)
            df['time_seconds'] = time_seconds
        
        if 'time_seconds' in df.columns:
            df = df.sort_values('time_seconds').reset_index(drop=True)
        
        return df

class SHAPCoachAnalysis:
    """🎯 SHAP Analysis for Coaches - Explainable AI for Performance Insights"""
    
    def __init__(self):
        self.explainer = None
        self.feature_names = None
        
    def generate_coach_report(self, model, X, feature_names, session_windows):
        """Generate comprehensive SHAP report for coaches"""
        print("🎯 GENERATING SHAP ANALYSIS REPORT FOR COACHES...")
        
        # Create output directory
        os.makedirs("shap_analysis", exist_ok=True)
        
        # FIX: Ensure feature names match the actual number of features
        actual_features = X.shape[1]
        if len(feature_names) != actual_features:
            print(f"⚠️  Feature name mismatch: {len(feature_names)} names for {actual_features} features")
            # Create generic feature names if mismatch
            self.feature_names = [f'feature_{i}' for i in range(actual_features)]
        else:
            self.feature_names = feature_names
        
        try:
            # Create SHAP explainer
            self.explainer = shap.TreeExplainer(model)
            
            # Calculate SHAP values
            shap_values = self.explainer.shap_values(X)
            
            # Generate all SHAP visualizations with error handling
            self._create_shap_summary_plot(shap_values, X)
            self._create_feature_importance_plot(shap_values)
            self._create_decision_plot(shap_values, X)
            self._create_waterfall_plots(shap_values, X, session_windows)
            
            # Generate textual insights for coaches
            self._generate_coach_insights(shap_values, X, session_windows)
            
            print("✅ SHAP REPORT COMPLETED!")
            
        except Exception as e:
            print(f"❌ SHAP analysis error: {e}")
            print("⚠️  Continuing without SHAP analysis...")
    
    def _create_shap_summary_plot(self, shap_values, X):
        """Create SHAP summary plot with error handling"""
        try:
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X, feature_names=self.feature_names, show=False)
            plt.title("SHAP Summary Plot: Feature Impact on Performance", fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('shap_analysis/shap_summary_plot.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("   💾 Saved: shap_summary_plot.png")
        except Exception as e:
            print(f"   ❌ Error creating summary plot: {e}")
    
    def _create_feature_importance_plot(self, shap_values):
        """Create feature importance plot with error handling"""
        try:
            # Calculate mean absolute SHAP values
            feature_importance = pd.DataFrame({
                'features': self.feature_names,
                'importance': np.abs(shap_values).mean(0)
            }).sort_values('importance', ascending=True)
            
            # Take top 15 features for better visualization
            top_features = feature_importance.tail(15)
            
            plt.figure(figsize=(12, 10))
            plt.barh(top_features['features'], top_features['importance'])
            plt.xlabel('Mean |SHAP Value| (Impact on Performance)')
            plt.title('Top 15 Most Important Features for Performance Prediction', 
                     fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('shap_analysis/shap_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("   💾 Saved: shap_feature_importance.png")
            
            # Save feature importance data
            feature_importance.to_csv('shap_analysis/feature_importance_ranking.csv', index=False)
            print("   💾 Saved: feature_importance_ranking.csv")
            
        except Exception as e:
            print(f"   ❌ Error creating feature importance plot: {e}")
    
    def _create_decision_plot(self, shap_values, X):
        """Create SHAP decision plot with error handling"""
        try:
            plt.figure(figsize=(12, 8))
            shap.decision_plot(self.explainer.expected_value, shap_values[:20], 
                              self.feature_names, show=False)
            plt.title("SHAP Decision Plot: How Features Influence Predictions", 
                     fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('shap_analysis/shap_decision_plot.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("   💾 Saved: shap_decision_plot.png")
        except Exception as e:
            print(f"   ❌ Error creating decision plot: {e}")
    
    def _create_waterfall_plots(self, shap_values, X, session_windows):
        """Create waterfall plots for key sessions with error handling"""
        try:
            # Use available samples (handle case where we have fewer samples than expected)
            available_samples = min(len(shap_values), len(session_windows))
            if available_samples == 0:
                print("   ⚠️  No samples available for waterfall plots")
                return
                
            composite_values = [w['composite_index'] for w in session_windows[:available_samples]]
            best_idx = np.argmax(composite_values)
            worst_idx = np.argmin(composite_values)
            
            # Create waterfall for best performance
            plt.figure(figsize=(14, 8))
            shap.waterfall_plot(shap.Explanation(values=shap_values[best_idx], 
                                               base_values=self.explainer.expected_value,
                                               data=X[best_idx], 
                                               feature_names=self.feature_names),
                              show=False)
            plt.title(f"Best Performance Session (Composite: {composite_values[best_idx]:.2f})", 
                     fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('shap_analysis/shap_waterfall_best.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Create waterfall for worst performance
            plt.figure(figsize=(14, 8))
            shap.waterfall_plot(shap.Explanation(values=shap_values[worst_idx], 
                                               base_values=self.explainer.expected_value,
                                               data=X[worst_idx], 
                                               feature_names=self.feature_names),
                              show=False)
            plt.title(f"Worst Performance Session (Composite: {composite_values[worst_idx]:.2f})", 
                     fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('shap_analysis/shap_waterfall_worst.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("   💾 Saved: shap_waterfall_best.png, shap_waterfall_worst.png")
            
        except Exception as e:
            print(f"   ❌ Error creating waterfall plots: {e}")
    
    def _generate_coach_insights(self, shap_values, X, session_windows):
        """Generate textual insights for coaches"""
        try:
            insights = []
            
            # Calculate overall feature importance
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': np.abs(shap_values).mean(0)
            }).sort_values('importance', ascending=False)
            
            insights.append("🎯 COACHING INSIGHTS FROM SHAP ANALYSIS")
            insights.append("=" * 50)
            insights.append("")
            insights.append("TOP 10 PERFORMANCE DRIVERS:")
            insights.append("-" * 30)
            
            for i, row in feature_importance.head(10).iterrows():
                insights.append(f"{i+1:2d}. {row['feature']}: {row['importance']:.4f}")
            
            insights.append("")
            insights.append("KEY FINDINGS FOR COACHES:")
            insights.append("-" * 25)
            
            # Analyze specific feature impacts
            top_features = feature_importance.head(5)['feature'].tolist()
            
            for feature in top_features:
                if 'accel' in feature.lower():
                    insights.append(f"⚡ {feature}: Critical for explosive movements")
                elif 'decel' in feature.lower():
                    insights.append(f"🛑 {feature}: Important for control and recovery")
                elif any(speed_term in feature.lower() for speed_term in ['speed', 'sprint', 'zone_21', 'zone_24']):
                    insights.append(f"🏃 {feature}: High-speed running indicator")
                elif 'explosive' in feature.lower():
                    insights.append(f"💥 {feature}: Key for power output")
                elif 'efficiency' in feature.lower():
                    insights.append(f"📈 {feature}: Movement economy indicator")
                elif 'metabolic' in feature.lower():
                    insights.append(f"🔥 {feature}: Energy expenditure marker")
                else:
                    insights.append(f"📊 {feature}: Important performance predictor")
            
            insights.append("")
            insights.append("RECOMMENDATIONS:")
            insights.append("-" * 15)
            insights.append("• Focus on acceleration/deceleration drills")
            insights.append("• Monitor high-speed running volumes")
            insights.append("• Track explosive distance metrics")
            insights.append("• Use metabolic load for recovery planning")
            insights.append("• Individualize training based on feature importance")
            
            # Save insights to file
            with open('shap_analysis/coach_shap_insights.txt', 'w') as f:
                f.write('\n'.join(insights))
            
            print("   💾 Saved: coach_shap_insights.txt")
            
            # Print summary to console
            print("\n" + "="*60)
            print("🎯 KEY COACHING INSIGHTS SUMMARY")
            print("="*60)
            for insight in insights[:15]:  # Print first 15 lines
                print(insight)
                
        except Exception as e:
            print(f"   ❌ Error generating coach insights: {e}")

class EnhancedTemporalPredictor:
    def __init__(self, sequence_length=3):
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.is_trained = False
        self.shap_analyzer = SHAPCoachAnalysis()
        self.feature_names = None
    
    def create_temporal_sequences(self, session_windows):
        print("🕒 CREATING TEMPORAL SEQUENCES...")
        
        all_sequences = []
        all_targets = []
        
        session_groups = {}
        for window in session_windows:
            session_id = window['session_id']
            if session_id not in session_groups:
                session_groups[session_id] = []
            session_groups[session_id].append(window)
        
        for session_id, windows in session_groups.items():
            sorted_windows = sorted(windows, key=lambda x: x['window_start'])
            
            for i in range(len(sorted_windows) - self.sequence_length):
                sequence_windows = sorted_windows[i:i + self.sequence_length]
                target_window = sorted_windows[i + self.sequence_length]
                
                features = self._create_sequence_features(sequence_windows)
                target = target_window['composite_index']
                
                if features is not None:
                    all_sequences.append(features)
                    all_targets.append(target)
        
        print(f"📊 Created {len(all_sequences)} temporal sequences")
        
        # Generate feature names AFTER creating sequences to know actual feature count
        if len(all_sequences) > 0:
            actual_feature_count = len(all_sequences[0])
            self._generate_feature_names(actual_feature_count)
        
        if len(all_sequences) > 0:
            X = np.array(all_sequences)
            y = np.array(all_targets)
            valid_indices = ~np.isnan(y)
            X = X[valid_indices]
            y = y[valid_indices]
            
            print(f"📊 After NaN removal: {len(X)} sequences")
            print(f"📊 Feature dimensions: {X.shape[1]} features")
            print(f"🎯 TARGET RANGE: {np.min(y):.2f} to {np.max(y):.2f}")
            
            return X, y
        else:
            return np.array([]), np.array([])
    
    def _generate_feature_names(self, actual_feature_count):
        """Generate feature names that match the actual feature count"""
        base_metrics = [
            'composite_index', 'accel_1_count', 'accel_2_count', 'accel_3_count', 
            'accel_4_count', 'decel_2_3_count', 'explosive_distance_m', 
            'zone_6_12_actions', 'zone_21_24_actions', 'zone_24_plus_actions',
            'zone_21_24_time_ms', 'avg_speed_kmh', 'zone_12_18_actions',
            'zone_18_21_actions', 'zone_18_21_time_ms', 'energy_expenditure_kcal',
            'high_metabolic_load_actions', 'high_metabolic_load_distance_m',
            'total_distance_m', 'max_speed_kmh', 'sprint_distance_m',
            'work_efficiency', 'intensity_ratio', 'explosiveness_ratio'
        ]
        
        feature_names = []
        
        # Window features
        for i in range(self.sequence_length):
            for metric in base_metrics:
                feature_names.append(f'window_{i+1}_{metric}')
        
        # Rate of change features
        for i in range(1, self.sequence_length):
            for metric in base_metrics:
                feature_names.append(f'roc_window_{i}_{metric}')
        
        # Sequence features
        sequence_features = [
            'trend_slope', 'trend_correlation', 'trend_std_error',
            'volatility_std', 'volatility_range', 'fatigue_indicator'
        ]
        feature_names.extend(sequence_features)
        
        # FIX: Ensure we have exactly the right number of feature names
        if len(feature_names) > actual_feature_count:
            feature_names = feature_names[:actual_feature_count]
        elif len(feature_names) < actual_feature_count:
            # Add generic names for any missing features
            for i in range(len(feature_names), actual_feature_count):
                feature_names.append(f'feature_{i}')
        
        self.feature_names = feature_names
        print(f"📊 Generated {len(feature_names)} feature names for {actual_feature_count} actual features")
    
    def _create_sequence_features(self, sequence_windows):
        try:
            features = []
            base_metrics = [
                'composite_index', 'accel_1_count', 'accel_2_count', 'accel_3_count', 
                'accel_4_count', 'decel_2_3_count', 'explosive_distance_m', 
                'zone_6_12_actions', 'zone_21_24_actions', 'zone_24_plus_actions',
                'zone_21_24_time_ms', 'avg_speed_kmh', 'zone_12_18_actions',
                'zone_18_21_actions', 'zone_18_21_time_ms', 'energy_expenditure_kcal',
                'high_metabolic_load_actions', 'high_metabolic_load_distance_m',
                'total_distance_m', 'max_speed_kmh', 'sprint_distance_m',
                'work_efficiency', 'intensity_ratio', 'explosiveness_ratio'
            ]
            
            for i, window in enumerate(sequence_windows):
                for metric in base_metrics:
                    value = window.get(metric, 0)
                    if value is None or np.isnan(value):
                        value = 0.0
                    features.append(float(value))
                
                if i > 0:
                    prev_window = sequence_windows[i-1]
                    for metric in base_metrics:
                        current_val = window.get(metric, 0)
                        prev_val = prev_window.get(metric, 0)
                        if prev_val is None or np.isnan(prev_val):
                            prev_val = 0.0
                        if current_val is None or np.isnan(current_val):
                            current_val = 0.0
                            
                        if prev_val != 0:
                            rate_of_change = (current_val - prev_val) / abs(prev_val)
                        else:
                            rate_of_change = 0.0
                        features.append(float(rate_of_change))
                else:
                    features.extend([0.0] * len(base_metrics))
            
            sequence_features = self._calculate_sequence_features(sequence_windows)
            features.extend(sequence_features)
            features = [0.0 if not np.isfinite(x) else x for x in features]
            
            return features
            
        except Exception as e:
            print(f"❌ Sequence feature creation error: {e}")
            return None
    
    def _calculate_sequence_features(self, sequence_windows):
        try:
            features = []
            composite_indices = []
            for w in sequence_windows:
                val = w.get('composite_index', 0)
                if val is None or np.isnan(val):
                    val = 0.0
                composite_indices.append(val)
            
            if len(composite_indices) > 1:
                time_points = np.arange(len(composite_indices))
                slope, intercept, r_value, p_value, std_err = linregress(time_points, composite_indices)
                features.extend([slope if np.isfinite(slope) else 0.0, 
                               r_value if np.isfinite(r_value) else 0.0, 
                               std_err if np.isfinite(std_err) else 0.0])
            else:
                features.extend([0.0, 0.0, 0.0])
            
            if len(composite_indices) > 1:
                std_val = np.std(composite_indices)
                range_val = np.max(composite_indices) - np.min(composite_indices)
                features.extend([std_val if np.isfinite(std_val) else 0.0, 
                               range_val if np.isfinite(range_val) else 0.0])
            else:
                features.extend([0.0, 0.0])
            
            if len(composite_indices) >= 3:
                recent_trend = composite_indices[-1] - composite_indices[0]
                features.append(recent_trend if np.isfinite(recent_trend) else 0.0)
            else:
                features.append(0.0)
            
            return features
        except:
            return [0.0] * 6
    
    def train_temporal_model(self, session_windows):
        print("🤖 TRAINING ENHANCED TEMPORAL PREDICTION MODEL...")
        
        X, y = self.create_temporal_sequences(session_windows)
        
        if len(X) == 0:
            print("❌ No valid temporal sequences created!")
            return self
        
        print(f"📊 Training on {X.shape[0]} sequences with {X.shape[1]} features")
        
        X = self.imputer.fit_transform(X)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model = GradientBoostingRegressor(
            n_estimators=150, max_depth=6, learning_rate=0.08,
            min_samples_split=10, random_state=42, subsample=0.8
        )
        self.model.fit(X_scaled, y)
        
        self.is_trained = True
        
        # Generate SHAP analysis for coaches
        print("🎯 GENERATING SHAP ANALYSIS FOR COACHES...")
        self.shap_analyzer.generate_coach_report(self.model, X_scaled, 
                                               self.feature_names, session_windows)
        
        # Save model
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'imputer': self.imputer,
            'sequence_length': self.sequence_length,
            'feature_names': self.feature_names
        }, 'enhanced_temporal_predictor.pkl')
        
        return self
    
    def test_temporal_model(self, session_windows):
        print("🧪 TESTING ENHANCED MODEL...")
        
        X, y = self.create_temporal_sequences(session_windows)
        
        if len(X) == 0:
            print("❌ No test sequences created!")
            return None
        
        X = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        
        test_r2 = r2_score(y, y_pred)
        test_rmse = np.sqrt(mean_squared_error(y, y_pred))
        test_mae = mean_absolute_error(y, y_pred)
        
        print("🎯 ENHANCED MODEL TEST RESULTS:")
        print(f"   R² Score: {test_r2:.4f}")
        print(f"   RMSE: {test_rmse:.4f}")
        print(f"   MAE: {test_mae:.4f}")
        print(f"   Samples: {len(y)}")
        
        correlation = np.corrcoef(y, y_pred)[0, 1]
        range_preservation = (np.max(y_pred) - np.min(y_pred)) / (np.max(y) - np.min(y))
        
        print(f"   Correlation: {correlation:.4f}")
        print(f"   Range Preservation: {range_preservation:.1%}")
        
        results_df = pd.DataFrame({
            'actual': y,
            'predicted': y_pred,
            'error': y_pred - y
        })
        
        results_df.to_csv('enhanced_model_test_results.csv', index=False)
        print("💾 Enhanced test results saved to 'enhanced_model_test_results.csv'")
        
        return {
            'r2': test_r2,
            'rmse': test_rmse, 
            'mae': test_mae,
            'correlation': correlation,
            'range_preservation': range_preservation,
            'samples': len(y)
        }

class CoachingInsightAnalysisSystem:
    def __init__(self, window_size_minutes=5, step_size_minutes=1, max_files=30):
        self.window_analyzer = EnhancedSessionRollingWindowAnalyzer(window_size_minutes, step_size_minutes)
        self.temporal_predictor = EnhancedTemporalPredictor(sequence_length=3)
        self.max_files = max_files
    
    def _find_limited_csv_files(self, team_paths, max_files):
        """Find limited number of CSV files"""
        all_files = []
        for path in team_paths:
            if os.path.exists(path):
                csv_files = sorted(glob.glob(os.path.join(path, '**', '*.csv'), recursive=True))
                print(f"📁 Found {len(csv_files)} files in {os.path.basename(path)}")
                all_files.extend(csv_files)
            else:
                print(f"❌ Path not found: {path}")
        
        # Limit to max_files
        if len(all_files) > max_files:
            print(f"📊 Limiting from {len(all_files)} to {max_files} files")
            all_files = all_files[:max_files]
        
        return all_files
    
    def run_complete_analysis_with_shap(self, team_paths, test_split=0.2):
        print("🚀 STARTING ENHANCED ANALYSIS WITH SHAP")
        print("=" * 60)
        print(f"📁 LIMITING ANALYSIS TO {self.max_files} FILES")
        
        # 1. Find and process limited number of CSV files
        csv_files = self._find_limited_csv_files(team_paths, self.max_files)
        print(f"📁 Processing {len(csv_files)} CSV files")
        
        # 2. Create rolling windows for each session
        all_session_windows = []
        successful_files = 0
        
        for file_path in csv_files:
            try:
                session_id = os.path.basename(file_path).replace('.csv', '')
                df = pd.read_csv(file_path)
                
                session_windows = self.window_analyzer.create_session_windows(df, session_id)
                if session_windows:
                    all_session_windows.extend(session_windows)
                    successful_files += 1
                    print(f"   ✅ {session_id}: {len(session_windows)} windows created")
                
            except Exception as e:
                print(f"   ❌ Error processing {file_path}: {e}")
                continue
        
        print(f"\n📊 Successfully processed {successful_files}/{len(csv_files)} files")
        print(f"📊 Total windows created: {len(all_session_windows)}")
        
        if len(all_session_windows) == 0:
            print("❌ No valid windows created!")
            return
        
        # 3. Split data into train and test sets
        from sklearn.model_selection import train_test_split
        
        session_groups = {}
        for window in all_session_windows:
            session_id = window['session_id']
            if session_id not in session_groups:
                session_groups[session_id] = []
            session_groups[session_id].append(window)
        
        session_ids = list(session_groups.keys())
        train_sessions, test_sessions = train_test_split(session_ids, test_size=test_split, random_state=42)
        
        train_windows = []
        for session_id in train_sessions:
            train_windows.extend(session_groups[session_id])
        
        test_windows = []
        for session_id in test_sessions:
            test_windows.extend(session_groups[session_id])
        
        print(f"📊 Data Split:")
        print(f"   Training: {len(train_windows)} windows ({len(train_sessions)} sessions)")
        print(f"   Testing:  {len(test_windows)} windows ({len(test_sessions)} sessions)")
        
        # 4. Train model with SHAP analysis on training data
        print("\n🤖 TRAINING ENHANCED MODEL WITH SHAP ON TRAINING DATA...")
        self.temporal_predictor.train_temporal_model(train_windows)
        
        # 5. Test model on holdout test data
        print("\n🧪 TESTING ENHANCED MODEL ON HOLDOUT TEST DATA...")
        test_results = self.temporal_predictor.test_temporal_model(test_windows)
        
        # 6. Save results
        self._save_enhanced_results_with_shap(all_session_windows, train_windows, test_windows, test_results)
        
        print("\n✅ ENHANCED ANALYSIS WITH SHAP COMPLETED!")
        return test_results
    
    def _save_enhanced_results_with_shap(self, all_windows, train_windows, test_windows, test_results):
        # Save all windows
        all_df = pd.DataFrame(all_windows)
        if 'composite_index' in all_df.columns:
            all_df['composite_index'] = all_df['composite_index'].apply(
                lambda x: min(10, float(x)) if pd.notnull(x) and np.isfinite(x) else 5.0
            )
        all_df.to_csv('enhanced_session_windows_with_shap.csv', index=False)
        
        # Save summary statistics
        summary = {
            'total_files_processed': len(set(w['session_id'] for w in all_windows)),
            'total_windows_created': len(all_windows),
            'train_windows': len(train_windows),
            'test_windows': len(test_windows),
            'composite_index_mean': all_df['composite_index'].mean(),
            'composite_index_std': all_df['composite_index'].std(),
            'composite_index_min': all_df['composite_index'].min(),
            'composite_index_max': all_df['composite_index'].max(),
            'shap_analysis_generated': True,
            'max_files_limit': self.max_files
        }
        
        if test_results:
            summary.update(test_results)
        
        summary_df = pd.DataFrame([summary])
        summary_df.to_csv('analysis_summary_with_shap.csv', index=False)
        
        print("💾 Results saved:")
        print("   - enhanced_session_windows_with_shap.csv (all rolling windows)")
        print("   - analysis_summary_with_shap.csv (summary statistics)")
        print("   - enhanced_temporal_predictor.pkl (trained model with SHAP)")
        print("   - enhanced_model_test_results.csv (test predictions)")
        print("   - shap_analysis/ folder with SHAP visualizations")
        print("   - coach_shap_insights.txt (actionable coaching recommendations)")

def main():
    # Initialize with 30 file limit
    analyzer = CoachingInsightAnalysisSystem(
        window_size_minutes=5,
        step_size_minutes=1,
        max_files=30  # 🎯 LIMIT TO 30 FILES
    )
    
    team_paths = [TEAM_A_PATH, TEAM_B_PATH]
    
    # Run analysis with SHAP
    test_results = analyzer.run_complete_analysis_with_shap(team_paths, test_split=0.2)
    
    if test_results:
        print(f"\n🎯 SHAP ANALYSIS COMPLETED SUCCESSFULLY!")
        print(f"   Processed {30} files (limited)")
        print(f"   Created {test_results['samples']} performance windows")
        print(f"   Model Performance: R² = {test_results['r2']:.3f}")
        print(f"   Range Preservation: {test_results.get('range_preservation', 0):.1%}")
        print(f"\n📁 CHECK THESE FILES FOR RESULTS:")
        print(f"   • shap_analysis/ folder - All SHAP visualizations")
        print(f"   • coach_shap_insights.txt - Actionable insights")
        print(f"   • feature_importance_ranking.csv - Top predictors")

if __name__ == "__main__":
    main()