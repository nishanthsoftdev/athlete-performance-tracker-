import os
import pandas as pd
import numpy as np
import glob
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class EnhancedSoccerPCA:
    def __init__(self):
        self.required_columns = ['player_name', 'time', 'lat', 'lon', 'speed', 'heart_rate', 
                                'accl_x', 'accl_y', 'accl_z']
        self.original_variables = [
            'C1_A', 'C1_B', 'C1_C', 'C1_D', 'C1_E', 'C1_F', 'C1_G',
            'C2_A', 'C2_B', 'C2_C', 'C3_A', 'C3_B', 'C3_C', 'C3_D',
            'C3_E', 'C3_F', 'C3_G'
        ]
        self.hr_variables = [
            'HR_mean', 'HR_std', 'HR_max', 'HRV_RMSSD', 'HR_zone4_time',
            'HR_zone5_time', 'HR_slope', 'HR_auc', 'TRIMP'
        ]
        
    def extract_features_from_files(self, root_dirs, sample_files=100):
        """Extract features from multiple files for PCA analysis"""
        print("🚀 Starting feature extraction for PCA analysis...")
        
        csv_files = self.find_csv_files(root_dirs)
        if not csv_files:
            print("❌ No CSV files found!")
            return None
            
        sample_files = min(sample_files, len(csv_files))
        print(f"📊 Analyzing {sample_files} files for PCA...")
        
        all_features = []
        file_info = []
        
        for i, file_path in enumerate(csv_files[:sample_files]):
            print(f"📁 Processing file {i+1}/{sample_files}: {os.path.basename(file_path)}")
            
            features = self.process_single_file(file_path)
            if features:
                all_features.append(features)
                file_info.append({
                    'file_name': os.path.basename(file_path),
                    'player_name': features.get('player_name', 'unknown'),
                    'duration': features.get('duration_seconds', 0)
                })
        
        if not all_features:
            print("❌ No valid features extracted!")
            return None
            
        # Create features DataFrame
        feature_df = pd.DataFrame(all_features)
        feature_df = feature_df.dropna()
        
        print(f"✅ Successfully extracted features from {len(feature_df)} files")
        print(f"📊 Feature matrix shape: {feature_df.shape}")
        
        return feature_df, file_info
    
    def perform_enhanced_pca(self, feature_df):
        """Perform PCA analysis following the paper's methodology"""
        print("\n🎯 Performing Enhanced PCA Analysis...")
        
        # Select all variables (original + HR)
        all_vars = self.original_variables + self.hr_variables
        available_vars = [var for var in all_vars if var in feature_df.columns]
        
        print(f"📈 Using {len(available_vars)} variables for PCA:")
        print(f"   Original: {[v for v in self.original_variables if v in available_vars]}")
        print(f"   HR Metrics: {[v for v in self.hr_variables if v in available_vars]}")
        
        X = feature_df[available_vars]
        
        # Remove highly correlated variables (r > 0.9) as in paper
        correlation_matrix = X.corr().abs()
        upper_tri = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > 0.9)]
        
        if to_drop:
            print(f"🗑️  Removing highly correlated variables: {to_drop}")
            X = X.drop(columns=to_drop)
            available_vars = [v for v in available_vars if v not in to_drop]
        
        # Standardize the data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform PCA
        pca = PCA()
        pca.fit(X_scaled)
        
        # Analyze components
        n_components = sum(pca.explained_variance_ratio_ > 1/len(available_vars))
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        
        print(f"\n📊 PCA RESULTS:")
        print(f"   Total variance explained: {cumulative_variance[n_components-1]:.1%}")
        print(f"   Number of significant components: {n_components}")
        
        # Print component details
        for i in range(n_components):
            variance = pca.explained_variance_ratio_[i]
            cumulative = cumulative_variance[i]
            print(f"   Component {i+1}: {variance:.1%} (Cumulative: {cumulative:.1%})")
        
        # Analyze component loadings
        self.analyze_component_loadings(pca, X.columns, n_components)
        
        return pca, X_scaled, available_vars, scaler
    
    def analyze_component_loadings(self, pca, feature_names, n_components):
        """Analyze which variables load on each component"""
        print(f"\n🔍 COMPONENT LOADINGS ANALYSIS:")
        
        loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
        
        for comp_idx in range(n_components):
            print(f"\n📦 Component {comp_idx + 1}:")
            
            # Get loadings for this component
            comp_loadings = loadings[:, comp_idx]
            
            # Sort by absolute loading value
            loading_df = pd.DataFrame({
                'feature': feature_names,
                'loading': comp_loadings,
                'abs_loading': np.abs(comp_loadings)
            }).sort_values('abs_loading', ascending=False)
            
            # Show top 10 variables for this component
            top_variables = loading_df.head(10)
            
            for _, row in top_variables.iterrows():
                print(f"   {row['feature']}: {row['loading']:.3f}")
            
            # Interpret component based on top variables
            self.interpret_component(top_variables, comp_idx + 1)
    
    def interpret_component(self, top_variables, comp_number):
        """Interpret what each component represents"""
        top_features = top_variables['feature'].tolist()
        
        # Check for acceleration-related variables
        accel_vars = [v for v in top_features if any(accel in v for accel in ['C1_', 'accel'])]
        speed_vars = [v for v in top_features if any(speed in v for speed in ['C2_', 'C3_', 'speed'])]
        hr_vars = [v for v in top_features if v.startswith('HR_')]
        
        interpretation = []
        
        if accel_vars:
            interpretation.append("Acceleration/Deceleration Performance")
        if speed_vars:
            if any('C2_' in v for v in speed_vars):  # High-speed variables
                interpretation.append("High-Intensity Running")
            else:
                interpretation.append("Medium-Intensity Running")
        if hr_vars:
            interpretation.append("Cardiovascular Load")
        
        if interpretation:
            print(f"   💡 Interpretation: {' + '.join(interpretation)}")
        else:
            print(f"   💡 Interpretation: Mixed performance factors")
    
    def create_enhanced_composite_index(self, pca, X_scaled, feature_df, n_components=3):
        """Create enhanced composite index using PCA scores"""
        print(f"\n🎯 Creating Enhanced Composite Index...")
        
        # Get PCA scores
        pca_scores = pca.transform(X_scaled)
        
        # Use first n_components to create composite score
        composite_scores = np.sum(pca_scores[:, :n_components], axis=1)
        
        # Normalize to 0-10 scale as in paper
        min_score = np.min(composite_scores)
        max_score = np.max(composite_scores)
        normalized_scores = 10 * (composite_scores - min_score) / (max_score - min_score)
        
        # Add scores to feature dataframe
        result_df = feature_df.copy()
        result_df['pca_composite_score'] = composite_scores
        result_df['normalized_index'] = normalized_scores
        
        print(f"📊 Composite Index Statistics:")
        print(f"   Min: {np.min(normalized_scores):.2f}")
        print(f"   Max: {np.max(normalized_scores):.2f}")
        print(f"   Mean: {np.mean(normalized_scores):.2f}")
        print(f"   Std: {np.std(normalized_scores):.2f}")
        
        return result_df
    
    def plot_pca_results(self, pca, feature_names):
        """Create visualization of PCA results"""
        print("\n📈 Creating PCA visualizations...")
        
        # Scree plot
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        components = range(1, len(pca.explained_variance_ratio_) + 1)
        plt.bar(components, pca.explained_variance_ratio_)
        plt.plot(components, np.cumsum(pca.explained_variance_ratio_), 'ro-')
        plt.xlabel('Principal Components')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Scree Plot')
        plt.grid(True, alpha=0.3)
        
        # Component loadings heatmap (first 3 components)
        plt.subplot(1, 3, 2)
        loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
        top_features_idx = np.argsort(np.abs(loadings[:, 0]))[-10:]  # Top 10 for component 1
        sns.heatmap(loadings[top_features_idx, :3], 
                   xticklabels=['Comp1', 'Comp2', 'Comp3'],
                   yticklabels=[feature_names[i] for i in top_features_idx],
                   cmap='RdBu_r', center=0, annot=True, fmt='.2f')
        plt.title('Top Feature Loadings\n(First 3 Components)')
        
        # Variance explained
        plt.subplot(1, 3, 3)
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        plt.plot(components, cumulative_variance * 100, 'bo-')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Variance Explained (%)')
        plt.title('Cumulative Variance Explained')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 100)
        
        plt.tight_layout()
        plt.savefig('pca_analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # Helper methods (same as before but optimized for PCA)
    def find_csv_files(self, root_dirs):
        csv_files = []
        for root_dir in root_dirs:
            pattern = os.path.join(root_dir, '**', '*.csv')
            files = glob.glob(pattern, recursive=True)
            csv_files.extend(files)
        return csv_files
    
    def process_single_file(self, file_path):
        """Process single file and extract all features"""
        try:
            df = pd.read_csv(file_path)
            
            if len(df) < 100:  # Skip very short files
                return None
            
            # Basic preprocessing
            df = self.clean_data(df)
            df_resampled = self.resample_to_1hz(df)
            
            if len(df_resampled) < 60:  # Skip files with less than 1 minute of data
                return None
            
            # Calculate features
            original_features = self.calculate_original_variables(df_resampled)
            hr_features = self.calculate_hr_metrics(df_resampled)
            
            # Combine all features
            all_features = {**original_features, **hr_features}
            all_features['player_name'] = df['player_name'].iloc[0] if 'player_name' in df.columns else 'unknown'
            all_features['duration_seconds'] = len(df_resampled)
            all_features['file_name'] = os.path.basename(file_path)
            
            return all_features
            
        except Exception as e:
            print(f"❌ Error processing {os.path.basename(file_path)}: {e}")
            return None
    
    def clean_data(self, df):
        df['datetime'] = pd.to_datetime(df['time'], format='%H:%M:%S.%f', errors='coerce')
        df = df.dropna(subset=['datetime'])
        df = df.sort_values('datetime')
        df['accel_magnitude'] = np.sqrt(df['accl_x']**2 + df['accl_y']**2 + df['accl_z']**2)
        df = df[(df['heart_rate'] > 40) & (df['heart_rate'] < 220)]
        df = df[(df['speed'] >= 0) & (df['speed'] <= 15)]
        return df
    
    def resample_to_1hz(self, df):
        try:
            df_resampled = df.set_index('datetime').resample('1S').agg({
                'lat': 'mean', 'lon': 'mean', 'speed': 'mean',
                'heart_rate': 'mean', 'accel_magnitude': 'mean',
                'accl_x': 'mean', 'accl_y': 'mean', 'accl_z': 'mean'
            }).reset_index()
            df_resampled['player_name'] = df['player_name'].iloc[0]
            return df_resampled.reset_index(drop=True)
        except:
            return df
    
    def calculate_original_variables(self, df):
        features = {}
        speed_kmh = df['speed'] * 3.6
        
        # Speed zones
        features['C2_A'] = np.sum((speed_kmh >= 21) & (speed_kmh < 24))
        features['C2_B'] = np.sum(speed_kmh >= 24)
        features['C3_B'] = np.sum((speed_kmh >= 12) & (speed_kmh < 18))
        features['C3_C'] = np.sum((speed_kmh >= 18) & (speed_kmh < 21))
        features['C1_G'] = np.sum((speed_kmh >= 6) & (speed_kmh < 12))
        
        features['C2_C'] = features['C2_A']
        features['C3_D'] = features['C3_C']
        
        # Acceleration variables
        accel_data = np.abs(df['accel_magnitude'].values - 9.8)
        features['C1_A'] = np.sum((accel_data >= 2) & (accel_data < 3))
        features['C1_B'] = np.sum((accel_data >= 3) & (accel_data < 4))
        features['C1_C'] = np.sum((accel_data >= 4) & (accel_data < 5))
        features['C1_D'] = np.sum((accel_data >= 5) & (accel_data < 6))
        
        if len(speed_kmh) > 1:
            speed_diff = np.diff(speed_kmh)
            decel_magnitude = np.abs(speed_diff[speed_diff < 0])
            features['C1_E'] = np.sum((decel_magnitude >= 2) & (decel_magnitude < 3))
        else:
            features['C1_E'] = 0
        
        explosive_mask = accel_data > 1.12
        features['C1_F'] = np.sum(speed_kmh[explosive_mask]) / 3.6 if np.sum(explosive_mask) > 0 else 0
        features['C3_A'] = np.mean(speed_kmh) if len(speed_kmh) > 0 else 0
        features['C3_E'] = self.estimate_energy_expenditure(df['heart_rate'], speed_kmh)
        
        high_metabolic_mask = (speed_kmh > 18) | (accel_data > 3)
        features['C3_F'] = np.sum(high_metabolic_mask)
        features['C3_G'] = np.sum(speed_kmh[high_metabolic_mask]) / 3.6 if np.sum(high_metabolic_mask) > 0 else 0
        
        return features
    
    def calculate_hr_metrics(self, df):
        features = {}
        hr_data = df['heart_rate'].values
        
        if len(hr_data) == 0:
            return features
            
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
        
        return features
    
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

import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

class SoccerPLSSEM:
    def __init__(self):
        # Define latent constructs based on your PCA results and paper
        self.latent_constructs = {
            'acceleration_performance': [
                'C1_A', 'C1_B', 'C1_C', 'C1_D', 'C1_E', 'C1_F'
            ],
            'high_intensity_running': [
                'C2_A', 'C2_B', 'C2_C'
            ],
            'medium_intensity_metabolic': [
                'C3_A', 'C3_B', 'C3_C', 'C3_D', 'C3_E', 'C3_F', 'C3_G'
            ],
            'cardiovascular_response': [
                'HR_mean', 'HR_max', 'HR_zone4_time', 'HR_zone5_time', 
                'HR_auc', 'TRIMP', 'HRV_RMSSD'
            ]
        }
    
    def prepare_data_for_pls(self, feature_df):
        """Prepare data for PLS-SEM analysis"""
        print("🎯 Preparing data for PLS-SEM analysis...")
        
        # We need a target variable - let's create one based on expert knowledge
        # In practice, this could be coach ratings, match outcomes, etc.
        feature_df = self.create_target_variable(feature_df)
        
        # Select variables for PLS-SEM
        all_vars = []
        for construct_vars in self.latent_constructs.values():
            all_vars.extend([v for v in construct_vars if v in feature_df.columns])
        
        X = feature_df[all_vars]
        y = feature_df['performance_target']
        
        print(f"📊 PLS-SEM data shape: {X.shape}")
        print(f"   Predictors: {len(all_vars)} variables")
        print(f"   Target: performance_target")
        
        return X, y, all_vars
    
    def create_target_variable(self, feature_df):
        """Create a target variable for PLS-SEM (since we don't have real outcomes)"""
        # This is a proxy - in real research, you'd use actual performance outcomes
        # Based on domain knowledge of what constitutes good performance
        
        # High performers: good movement + efficient cardiovascular response
        movement_score = (
            feature_df['C1_F'] +  # Explosive distance
            feature_df['C2_B'] +  # High-speed actions
            feature_df['C3_G']    # High-metabolic distance
        )
        
        # Cardiovascular efficiency: good performance with reasonable HR
        efficiency_score = movement_score / (1 + feature_df['HR_mean']/100)
        
        # Combine into target (0-10 scale)
        feature_df['performance_target'] = (
            0.7 * (movement_score / movement_score.max() * 10) +
            0.3 * (efficiency_score / efficiency_score.max() * 10)
        )
        
        return feature_df
    
    def perform_pls_analysis(self, X, y, n_components=4):
        """Perform PLS regression analysis"""
        print(f"\n🎯 Performing PLS-SEM with {n_components} components...")
        
        # Standardize data
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        
        X_scaled = scaler_X.fit_transform(X)
        y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).ravel()
        
        # PLS regression
        pls = PLSRegression(n_components=n_components)
        pls.fit(X_scaled, y_scaled)
        
        # Cross-validation
        cv_scores = cross_val_score(pls, X_scaled, y_scaled, cv=5, scoring='r2')
        
        print(f"📊 PLS-SEM Results:")
        print(f"   R² Score: {pls.score(X_scaled, y_scaled):.3f}")
        print(f"   Cross-val R²: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        print(f"   X weights shape: {pls.x_weights_.shape}")
        print(f"   Y weights shape: {pls.y_weights_.shape}")
        
        return pls, scaler_X, scaler_y, cv_scores
    
    def analyze_pls_weights(self, pls, feature_names):
        """Analyze PLS component weights and create composite index"""
        print(f"\n🔍 Analyzing PLS-SEM Weights...")
        
        # Get variable importance from PLS weights
        variable_importance = np.abs(pls.x_weights_).sum(axis=1)
        importance_df = pd.DataFrame({
            'variable': feature_names,
            'importance': variable_importance,
            'weight_comp1': pls.x_weights_[:, 0],
            'weight_comp2': pls.x_weights_[:, 1],
            'weight_comp3': pls.x_weights_[:, 2],
            'weight_comp4': pls.x_weights_[:, 3]
        }).sort_values('importance', ascending=False)
        
        print(f"🏆 Top 10 Most Important Variables:")
        for i, row in importance_df.head(10).iterrows():
            print(f"   {row['variable']}: {row['importance']:.3f}")
        
        return importance_df
    
    def create_pls_composite_index(self, pls, X, feature_names, scaler_X, scaler_y):
        """Create final composite index using PLS-SEM results"""
        print(f"\n🎯 Creating PLS-SEM Composite Index...")
        
        # Transform data using PLS
        X_scaled = scaler_X.transform(X)
        pls_scores = pls.transform(X_scaled)
        
        # Use first few components for composite score (like the paper)
        composite_scores = np.sum(pls_scores[:, :3], axis=1)
        
        # Normalize to 0-10 scale
        min_score = np.min(composite_scores)
        max_score = np.max(composite_scores)
        normalized_scores = 10 * (composite_scores - min_score) / (max_score - min_score)
        
        print(f"📊 PLS Composite Index Statistics:")
        print(f"   Min: {np.min(normalized_scores):.2f}")
        print(f"   Max: {np.max(normalized_scores):.2f}") 
        print(f"   Mean: {np.mean(normalized_scores):.2f}")
        print(f"   Std: {np.std(normalized_scores):.2f}")
        
        return normalized_scores
    
    def plot_pls_results(self, pls, feature_names, importance_df):
        """Visualize PLS-SEM results"""
        print(f"\n📈 Creating PLS-SEM visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Variable importance
        axes[0, 0].barh(importance_df['variable'].head(15), importance_df['importance'].head(15))
        axes[0, 0].set_title('Top 15 Most Important Variables\n(PLS-SEM)')
        axes[0, 0].set_xlabel('Importance Score')
        
        # 2. Component weights heatmap
        top_vars = importance_df.head(10)['variable'].tolist()
        top_indices = [feature_names.index(var) for var in top_vars]
        weights_heatmap = pls.x_weights_[top_indices, :4]  # First 4 components
        
        im = axes[0, 1].imshow(weights_heatmap, cmap='RdBu_r', aspect='auto')
        axes[0, 1].set_xticks(range(4))
        axes[0, 1].set_xticklabels([f'Comp{i+1}' for i in range(4)])
        axes[0, 1].set_yticks(range(len(top_vars)))
        axes[0, 1].set_yticklabels(top_vars)
        plt.colorbar(im, ax=axes[0, 1])
        axes[0, 1].set_title('PLS Component Weights\n(Top 10 Variables)')
        
        # 3. Variance explained
        x_scores = pls.x_scores_
        explained_variance = [np.var(x_scores[:, i]) for i in range(x_scores.shape[1])]
        total_variance = sum(explained_variance)
        explained_ratio = [v/total_variance for v in explained_variance]
        
        axes[1, 0].bar(range(1, len(explained_ratio)+1), explained_ratio[:6])
        axes[1, 0].plot(range(1, len(explained_ratio)+1), np.cumsum(explained_ratio[:6]), 'ro-')
        axes[1, 0].set_xlabel('PLS Components')
        axes[1, 0].set_ylabel('Explained Variance Ratio')
        axes[1, 0].set_title('PLS Explained Variance')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Latent construct contributions
        construct_importance = {}
        for construct, variables in self.latent_constructs.items():
            construct_vars = [v for v in variables if v in feature_names]
            if construct_vars:
                var_indices = [feature_names.index(var) for var in construct_vars]
                construct_importance[construct] = importance_df.loc[
                    importance_df['variable'].isin(construct_vars), 'importance'
                ].sum()
        
        axes[1, 1].pie(construct_importance.values(), labels=construct_importance.keys(), autopct='%1.1f%%')
        axes[1, 1].set_title('Latent Construct Contributions')
        
        plt.tight_layout()
        plt.savefig('pls_sem_results.png', dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    ROOT_DIRS = [
        r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamA-2020',
        r'c:\Users\mukun\OneDrive\Desktop\New folder (2)\objective-TeamB-2020'
    ]
    
    # 1. Initialize PCA analyzer (your existing code)
    analyzer = EnhancedSoccerPCA()
    
    # 2. Extract features from files (your existing code)
    feature_df, file_info = analyzer.extract_features_from_files(ROOT_DIRS, sample_files=100)
    
    if feature_df is not None:
        print("=" * 60)
        print("🔬 STEP 1: PCA ANALYSIS (Structure Discovery)")
        print("=" * 60)
        
        # 3. Perform PCA analysis (your existing code)
        pca, X_scaled, selected_vars, scaler = analyzer.perform_enhanced_pca(feature_df)
        
        # 4. Create PCA-based composite index (your existing code)
        pca_result_df = analyzer.create_enhanced_composite_index(pca, X_scaled, feature_df)
        
        print("\n" + "=" * 60)
        print("🔬 STEP 2: PLS-SEM ANALYSIS (Optimal Weights)")
        print("=" * 60)
        
        # 5. NOW ADD PLS-SEM ANALYSIS
        pls_analyzer = SoccerPLSSEM()
        
        # Prepare data for PLS-SEM
        X, y, feature_names = pls_analyzer.prepare_data_for_pls(feature_df)
        
        # Perform PLS-SEM analysis
        pls, scaler_X, scaler_y, cv_scores = pls_analyzer.perform_pls_analysis(X, y)
        
        # Analyze PLS weights
        importance_df = pls_analyzer.analyze_pls_weights(pls, feature_names)
        
        # Create PLS-based composite index
        pls_scores = pls_analyzer.create_pls_composite_index(pls, X, feature_names, scaler_X, scaler_y)
        
        # 6. COMBINE RESULTS
        final_result_df = pca_result_df.copy()
        final_result_df['pls_composite_index'] = pls_scores
        
        # 7. COMPARE BOTH APPROACHES
        print("\n" + "=" * 60)
        print("📊 COMPARISON: PCA vs PLS-SEM COMPOSITE INDICES")
        print("=" * 60)
        
        print(f"PCA Composite Index:")
        print(f"   Mean: {final_result_df['normalized_index'].mean():.2f} ± {final_result_df['normalized_index'].std():.2f}")
        
        print(f"PLS-SEM Composite Index:")
        print(f"   Mean: {final_result_df['pls_composite_index'].mean():.2f} ± {final_result_df['pls_composite_index'].std():.2f}")
        
        correlation = np.corrcoef(final_result_df['normalized_index'], final_result_df['pls_composite_index'])[0,1]
        print(f"Correlation between PCA and PLS indices: {correlation:.3f}")
        
        # 8. SHOW TOP PERFORMANCES FROM BOTH METHODS
        print(f"\n🏆 TOP 5 PERFORMANCES - PCA METHOD:")
        top_5_pca = final_result_df.nlargest(5, 'normalized_index')[['file_name', 'normalized_index', 'player_name']]
        for i, (_, row) in enumerate(top_5_pca.iterrows(), 1):
            print(f"   {i}. {row['file_name']}: {row['normalized_index']:.2f}/10")
        
        print(f"\n🏆 TOP 5 PERFORMANCES - PLS-SEM METHOD:")
        top_5_pls = final_result_df.nlargest(5, 'pls_composite_index')[['file_name', 'pls_composite_index', 'player_name']]
        for i, (_, row) in enumerate(top_5_pls.iterrows(), 1):
            print(f"   {i}. {row['file_name']}: {row['pls_composite_index']:.2f}/10")
        
        # 9. SAVE ALL RESULTS
        final_result_df.to_csv('final_composite_indices.csv', index=False)
        importance_df.to_csv('pls_variable_importance.csv', index=False)
        
        print(f"\n💾 All results saved!")
        print(f"   Final indices: final_composite_indices.csv")
        print(f"   PLS variable importance: pls_variable_importance.csv")
        
        # 10. CREATE COMPARISON PLOT
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.scatter(final_result_df['normalized_index'], final_result_df['pls_composite_index'], alpha=0.6)
        plt.plot([0, 10], [0, 10], 'r--', alpha=0.5)
        plt.xlabel('PCA Composite Index')
        plt.ylabel('PLS-SEM Composite Index')
        plt.title(f'PCA vs PLS-SEM Composite Indices\n(Correlation: {correlation:.3f})')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        methods = ['PCA', 'PLS-SEM']
        means = [final_result_df['normalized_index'].mean(), final_result_df['pls_composite_index'].mean()]
        stds = [final_result_df['normalized_index'].std(), final_result_df['pls_composite_index'].std()]
        
        plt.bar(methods, means, yerr=stds, capsize=5, alpha=0.7)
        plt.ylabel('Composite Index Score')
        plt.title('Comparison of Method Averages')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('pca_vs_pls_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    else:
        print("❌ No valid features extracted!")