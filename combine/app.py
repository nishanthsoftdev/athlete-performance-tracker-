from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    try:
        file1 = request.files['file1']
        file2 = request.files['file2']

        df1 = pd.read_csv(file1)
        df2 = pd.read_csv(file2)

        df1.columns = df1.columns.str.strip()
        df2.columns = df2.columns.str.strip()

        def is_imu(df):
            return any(col in df.columns for col in ['X', 'Y', 'Z'])

        if is_imu(df1):
            imu_df = df1.copy()
            ecg_df = df2.copy()
        else:
            imu_df = df2.copy()
            ecg_df = df1.copy()

        for col in ['X','Y','Z']:
            if col not in imu_df.columns:
                imu_df[col] = 0

        ecg_col = None
        for col in ecg_df.columns:
            if 'ecg' in col.lower():
                ecg_col = col
                break

        if ecg_col:
            ecg_df = ecg_df.rename(columns={ecg_col:'ECG_Value'})
        else:
            ecg_df['ECG_Value'] = 0

        df = pd.concat([imu_df, ecg_df], axis=1)
        df = df.ffill().fillna(0)

        # Features
        df['acceleration'] = (df['X']**2 + df['Y']**2 + df['Z']**2)**0.5
        df['movement'] = df['acceleration'].diff().abs().fillna(0)

        np.random.seed(42)
        df['speed'] = df['movement']*10 + np.random.uniform(0.5,2,len(df))

        df['heart_rate'] = df['ECG_Value']/40

        if 'FSR1' in df.columns and 'FSR2' in df.columns:
            df['external_load'] = df['FSR1'] + df['FSR2']
        else:
            df['external_load'] = 0

        df['internal_load'] = df['heart_rate']*0.5
        df['efficiency'] = df['external_load']/(df['internal_load']+1)

        # FINAL STRUCTURED DATA
        final_df = pd.DataFrame()

        final_df['external_load_drop'] = df['external_load'].diff().fillna(0)
        final_df['efficiency_drop'] = df['efficiency'].diff().fillna(0)
        final_df['internal_load_current'] = df['internal_load']
        final_df['match_minute'] = np.arange(len(df))
        final_df['data_completeness'] = 100
        final_df['heart_rate_trend'] = df['heart_rate'].diff().fillna(0)
        final_df['speed_variance'] = df['speed'].rolling(3).var().fillna(0)
        final_df['acceleration_frequency'] = df['movement'].rolling(3).mean().fillna(0)

        final_df['player_name'] = "Player_1"
        final_df['team'] = "Team_A"
        final_df['total_matches'] = 5
        final_df['total_minutes'] = 450

        # SAVE CSV
        now = datetime.now()
        year = now.strftime("%Y")
        month = now.strftime("%B")

        path = f"data/{year}/{month}"
        os.makedirs(path, exist_ok=True)

        session = len(os.listdir(path)) + 1
        filename = f"session_{session}.csv"
        filepath = os.path.join(path, filename)

        final_df.to_csv(filepath, index=False)

        # GRAPH DATA
        graph_data = {
            "heart": df['heart_rate'].tolist(),
            "speed": df['speed'].tolist(),
            "acc": df['acceleration'].tolist()
        }

        return render_template(
            'index.html',
            graph_data=graph_data,
            table_data=final_df.to_dict(orient='records'),
            columns=final_df.columns.tolist(),
            download_file=filename
        )

    except Exception as e:
        return str(e)


@app.route('/download/<filename>')
def download(filename):
    now = datetime.now()
    year = now.strftime("%Y")
    month = now.strftime("%B")
    path = f"data/{year}/{month}/{filename}"
    return send_file(path, as_attachment=True)


if __name__ == '__main__':
    app.run(debug=True)