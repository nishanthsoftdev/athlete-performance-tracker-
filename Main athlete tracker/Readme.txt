# Athlete Performance Tracker

## Overview

Athlete Performance Tracker is a Python-based project designed to analyze athlete performance using wearable sensor data. The project processes ECG and IMU data, extracts meaningful features, applies machine learning techniques, and visualizes the results through an interactive dashboard.

## Features

- Sensor data preprocessing
- ECG and IMU data analysis
- Feature extraction
- PCA (Principal Component Analysis)
- Performance prediction
- Interactive dashboard for visualization

## Project Files

| File | Description |
|------|-------------|
| `21-10(preprocess).py` | Cleans and preprocesses raw sensor data |
| `21-10 ml model with pca.py` | Builds the machine learning model using PCA |
| `new prediction metrics 15-10.py` | Generates athlete performance metrics and predictions |
| `new_dashboard.py` | Dashboard for visualizing athlete performance |
| `PCA modelling with HR.py` | PCA analysis using heart rate data |

## Requirements

Install the required Python libraries:

```bash
pip install pandas numpy matplotlib scikit-learn streamlit
```

## How to Run

### Step 1

Clone or download the project.

### Step 2

Install the required packages.

```bash
pip install -r requirements.txt
```

If you don't have a requirements file, install the libraries manually.

### Step 3

Run the required script.

Example:

```bash
python new_dashboard.py
```

or

```bash
python "21-10(preprocess).py"
```

depending on the module you want to execute.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

## Future Improvements

- Real-time athlete monitoring
- Live sensor integration
- Cloud data storage
- Performance comparison across multiple athletes

## Author

Developed as part of the Athlete Performance Tracker project.