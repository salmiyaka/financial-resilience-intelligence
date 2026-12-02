# Financial Resilience Intelligence System

### An Expenditure-Based Household Analysis Platform

A Data Science and Machine Learning project that analyses household consumption patterns using India's Household Consumption Expenditure Survey (HCES) 2023–24.

## Project Overview

The Financial Resilience Intelligence System is designed to explore household expenditure patterns, compare rural and urban consumption, identify expenditure pressure, detect unusual spending patterns, and simulate hypothetical financial scenarios.

The project uses Python, Machine Learning, and Streamlit to transform household expenditure data into meaningful analytical insights through an interactive dashboard.

## Project Objectives

- Analyse household consumption and expenditure patterns.
- Compare rural and urban household expenditure.
- Identify groups of households with similar consumption behaviour.
- Detect unusual expenditure patterns using anomaly detection.
- Develop a relative expenditure pressure indicator.
- Simulate hypothetical changes in income, expenses, and savings.

## Dataset

**Source:** Household Consumption Expenditure Survey (HCES) 2023–24  
**Publisher:** Ministry of Statistics and Programme Implementation (MoSPI), Government of India.

The analysis uses household-level expenditure information from the HCES dataset.

Final analysis sample:
- Total households: 261,698
- Rural households: 154,217
- Urban households: 107,481

Original survey data is not included in this repository. Users must obtain the dataset from the official source and follow its data-use conditions.

Dataset source: https://microdata.gov.in/NADA/index.php/catalog/237

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Project Workflow

### 1. Data Collection and Preprocessing
- Loaded and explored HCES survey files.
- Identified household records across survey visits.
- Processed expenditure components.
- Handled missing records and prepared the analysis dataset.

### 2. Expenditure Analysis
Calculated household expenditure components:
- Food Expenditure
- Other Consumption Expenditure
- Clothing and Durable Expenditure
- Total Expenditure
- Monthly Per Capita Consumption Expenditure (MPCE)

### 3. Feature Engineering
Created additional analytical features, including:
- Food Expenditure Share
- Other Expenditure Share
- Clothing and Durable Share
- Log MPCE
- Household Size

### 4. Rural and Urban Analysis
Compared expenditure patterns, MPCE, household size, and expenditure composition between rural and urban households.

### 5. Machine Learning

**K-Means Clustering**

Used unsupervised machine learning to group households based on consumption behaviour and expenditure characteristics.

Two behavioural clusters were identified.

**Isolation Forest**

Used unsupervised anomaly detection to identify unusual household expenditure patterns. The analysis was performed separately for rural and urban households.

### 6. Expenditure Pressure Analysis

Developed a relative expenditure pressure indicator using sector-specific MPCE and food expenditure share thresholds.

### 7. Financial Scenario Simulator

Developed a hypothetical financial scenario simulator to explore how changes in income, expenses, and unexpected costs may affect monthly balance and savings.

### 8. Interactive Dashboard

Built an interactive Streamlit dashboard with the following sections:

1. Overview
2. Rural vs Urban Analysis
3. Behavioural Clusters
4. Expenditure Pressure
5. Anomaly Detection
6. Financial Scenario Simulator
7. Methodology & Limitations

The dashboard also provides downloadable analytical reports.

## Project Structure

```text
financial_resilience_intelligence/
│
├── dashboard/
│   └── app.py
│
├── datasets/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── src/
├── models/
├── reports/
├── visualizations/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/salmiyaka/financial-resilience-intelligence.git
```

### 2. Navigate to the project directory

```bash
cd financial-resilience-intelligence
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Obtain the HCES 2023–24 data from the official source, process it using the project notebooks, and place the required processed files in the expected local project directories.

The household-level dataset is intentionally excluded from this public repository.

### 5. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

## Important Methodological Limitations

- The project analyses household consumption expenditure, not complete household income, savings, debt, or bank transactions.
- K-Means clusters represent consumption behaviour and should not be interpreted as direct wealth categories.
- Isolation Forest identifies unusual patterns, not necessarily financial distress.
- The expenditure pressure indicator is a relative analytical measure, not an official poverty classification.
- The financial scenario simulator uses hypothetical user inputs and is not a predictive financial model.
- The analysis sample and calculated MPCE estimates should not be treated as an exact replication of official published HCES estimates.

## Project Type

Academic Data Science and Machine Learning Project

**Developed using Python, Machine Learning, and Streamlit.**