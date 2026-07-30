# Athlete Performance Tracker

A Flask-based web application for processing ECG and IMU sensor data to generate athlete performance metrics. The application combines uploaded sensor data, calculates performance features, and allows the processed data to be downloaded as a CSV file.

## Requirements

Before running the project, make sure Python is installed on your system.

You can check by running:

```bash
python --version
```

## Project Setup

Open a terminal and navigate to the project folder.

```bash
cd "E:\Athelet peromance tracker\combine"
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

If the above command doesn't work, try:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

Start the Flask server using:

```bash
python app.py
```

If everything is set up correctly, you'll see something similar to:

```
* Running on http://127.0.0.1:5000
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

## Project Structure

```
combine/
│── app.py
│── requirements.txt
│── templates/
│    └── index.html
│── static/
│── data/
```

## Features

- Upload ECG and IMU CSV files
- Automatic sensor data processing
- Calculates athlete performance metrics
- Displays processed results in the browser
- Download processed data as a CSV file

## Common Issue

### ModuleNotFoundError: No module named 'flask'

Install the required packages:

```bash
pip install -r requirements.txt
```

or

```bash
python -m pip install -r requirements.txt
```

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Matplotlib

## Author

Developed as part of the **Athlete Performance Tracker** project.