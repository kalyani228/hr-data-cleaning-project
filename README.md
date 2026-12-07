# HR Data Collection and Cleaning

A Python project that cleans and validates an HR employee dataset so it is ready for analysis.

## Dataset
Simulated HR data: 1,045 raw rows (including 45 duplicates), 18 columns.
After cleaning: 1,000 unique employees, 26 columns.

## What the code does
1. Loads the raw data as text so types are not guessed
2. Converts placeholders ("N/A", "-", "?") to real missing values
3. Trims text and standardises categories (department, gender, status, location)
4. Parses mixed date formats and converts salary and ratings to numbers
5. Removes duplicate records
6. Applies business-rule checks (e.g. termination before hire date)
7. Handles missing values (imputes some fields, leaves others null)
8. Runs 14 validation checks and exports the cleaned data

## Files
- `01_generate_raw_hr_data.py` - creates the raw dataset
- `02_clean_hr_data.py` - cleaning and validation pipeline
- `03_export_workbook_and_charts.py` - creates the Excel workbook
- `raw_hr_data.csv` - raw data
- `cleaned_hr_data.csv` - cleaned data
- `hr_cleaned_dataset.xlsx` - cleaned data, data dictionary and checks
- `cleaning_log.csv` - record of every cleaning action

## How to run
pip install pandas numpy openpyxl matplotlib
python 01_generate_raw_hr_data.py
python 02_clean_hr_data.py
python 03_export_workbook_and_charts.py
