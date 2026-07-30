# Athlete Performance Tracker

## Overview

Athlete Performance Tracker is a Python-based application developed to analyze athlete performance using wearable sensor data. The system processes ECG and IMU sensor readings, generates performance metrics, stores daily session data, and visualizes the results through a dashboard.

The project is organized into separate modules for data processing, analysis, and storage, making it easier to maintain and extend.

---

## Project Structure

```
Athlete Performance Tracker/
│
├── combine/
│   ├── app.py
│   ├── requirements.txt
│   ├── templates/
│   ├── static/
│   └── ...
│
├── Main/
│   ├── Data preprocessing
│   ├── Machine learning models
│   ├── PCA analysis
│   ├── Prediction scripts
│   └── Dashboard scripts
│
├── data/
│   ├── June/
│   │   ├── Day_01/
│   │   │   ├── session_1.csv
│   │   │   ├── session_2.csv
│   │   │   └── session_3.csv
│   │   ├── Day_02/
│   │   └── ...
│   ├── July/
│   ├── August/
│   ├── September/
│   ├── October/
│   ├── November/
│   └── December/
│
└── README.md
```

---

## Features

- Upload ECG and IMU sensor datasets
- Automatic data preprocessing
- Feature extraction
- PCA-based dimensionality reduction
- Athlete performance prediction
- Dashboard for performance visualization
- Organized session-wise data storage
- Export processed data as CSV

---

## Data Organization

The dataset is organized month-wise for easy access and analysis.

- Months: June to December
- Separate folder for each day
- Three session files are stored for every day

Example:

```
data/
└── June/
    └── Day_15/
        ├── session_1.csv
        ├── session_2.csv
        └── session_3.csv
```

This structure helps maintain athlete training records for every session throughout the season.

---

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## Installation

Clone or download the project and move to the **combine** folder.

```bash
cd combine
```

Install the required packages.

```bash
pip install -r requirements.txt
```

---

## Running the Project

Start the Flask application.

```bash
python app.py
```

After the server starts, open your browser and visit:

```
http://127.0.0.1:5000
```

---

## Folder Description

### combine/

Contains the Flask web application, templates, static files, and required dependencies.

### Main/

Contains the core implementation of the project, including preprocessing scripts, machine learning models, prediction modules, and dashboard code.

### data/

Stores processed athlete performance data.

The data is organized by:

- Month
- Day
- Session

Each day contains three session files representing separate athlete training sessions.

---

## Future Enhancements

- Real-time sensor integration
- Multi-athlete support
- Cloud database integration
- Live dashboard updates
- Advanced machine learning models
- Injury risk prediction

---

## Author

Developed as part of the **Athlete Performance Tracker** project.