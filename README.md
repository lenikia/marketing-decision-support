# Marketing Decision Support
A decision support system that analyzes customer purchasing behavior and marketing campaign performance to predict coupon redemption and recommend personalized marketing offers.

## Objective
The project investigates whether historical customer behavior and campaign performance can support better marketing decisions by identifying which customers and offers should be prioritized in future campaigns.

## Dataset
[AmExpert 2019 – Kaggle](https://www.kaggle.com/datasets/bharath901/amexpert-2019)
The dataset contains customer transactions, demographic information, marketing campaigns, coupons, products, and coupon redemption records.
- 1,582 customers
- 28 campaigns
- 1,116 coupons
- 74,066 products
- 1,324,566 transaction records
- 78,369 labelled offers
- 50,226 unlabelled offers

## Technologies
- Python
- Pandas
- NumPy
- SQLite
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Project Structure
| File | Description |
|---|---|
| `preprocessing.py` | Data inspection, cleaning, transformation, and validation. |
| `database.py` | SQLite database creation, table relationships, and analytical SQL queries. |
| `exploring.py` | Exploratory data analysis and data visualization. |
| `modeling.py` | Feature engineering, model training, prediction, and personalized recommendations. |
| `evaluation.py` | Model evaluation and comparison of marketing strategies. |
| `app.py` | Interactive Streamlit dashboard. |
| `requirements.txt` | Required Python packages. |
| `.gitignore` | Files excluded from version control. |
| `README.md` | Project documentation and execution instructions. |

## Getting Started
### Step 1: Obtain the Project
Clone the repository:
```bash
git clone https://github.com/lenikia/marketing-decision-support.git
cd marketing-decision-support
```
Alternatively, extract the submitted ZIP archive and open the project folder in VS Code.

### Step 2: Download the Dataset
Download the dataset from the Kaggle link provided above. Create a folder named `data` inside the project directory and place the following CSV files inside it:
```text
data/
├── campaign_data.csv
├── coupon_item_mapping.csv
├── customer_demographics.csv
├── customer_transaction_data.csv
├── item_data.csv
├── train.csv
├── test_QyjYwdj.csv
└── sample_submission_Byiv0dS.csv
```
The dataset and generated database are not included in the repository or submission archive.

### Step 3: Create a Virtual Environment
```bash
python3 -m venv .venv
```
Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```
On Windows:

```powershell
.venv\Scripts\activate
```

### Step 4: Install Dependencies
```bash
python -m pip install -r requirements.txt
```

## Execution Order
Run the following scripts from the project directory.

### 1. Data Preprocessing
```bash
python preprocessing.py
```
Inspects, cleans, transforms, and validates the datasets.

### 2. Database Creation
```bash
python database.py
```
Creates the `marketing.db` SQLite database, establishes table relationships, inserts the data, and executes analytical SQL queries.

### 3. Exploratory Data Analysis
```bash
python exploring.py
```
Analyzes campaign performance, customer behavior, coupon redemption, and purchasing patterns through descriptive statistics and visualizations. Close the displayed plot windows to return to the terminal when necessary.

### 4. Predictive Modeling
```bash
python modeling.py
```
Creates predictive features, compares classification models, predicts coupon redemption, and generates personalized offer recommendations.

### 5. Model Evaluation
```bash
python evaluation.py
```
Evaluates predictive performance and compares alternative marketing prioritization strategies.

### 6. Run the Streamlit Application
```bash
streamlit run app.py
```
The application will be available at:

http://localhost:8501

The database must be created before launching the application. Predictive results are generated when the relevant dashboard sections are accessed. To stop the application, press `Ctrl + C` in the terminal.

## Dashboard Features
- Overview of historical marketing performance.
- Interactive campaign and customer analysis.
- Comparison of campaign performance across customer segments.
- Predictive model evaluation.
- Personalized coupon recommendations.
- Customer, campaign, and recommendation filters.
- Marketing strategy simulation with adjustable offer selection budgets.
- CSV export of campaign results and recommendations.

## Key Findings
- The overall historical coupon redemption rate was 0.93%.
- Campaign type X achieved a higher overall redemption rate than type Y, but type Y performed better in some customer segments.
- Random Forest achieved the highest validation Average Precision among the four evaluated models.
- In the internal historical test, the predictive strategy captured approximately 58% of observed redemptions while selecting approximately 10% of available offers.
- The predictive strategy captured approximately 5.82 times as many observed redemptions as random selection at the same selection budget.

## Limitations
The project uses historical observational data and does not establish causal marketing effects. External prediction outcomes, campaign costs, and profit margins are unavailable. Recommendations represent estimated redemption propensity rather than guaranteed conversions or financial returns.
