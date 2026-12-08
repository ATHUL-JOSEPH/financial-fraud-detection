```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/ATHUL-JOSEPH/financial-fraud-detection.git
   cd financial-fraud-detection
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Setup

Large dataset files are excluded from this repository. To retrain the models from scratch:
1. Download the **IEEE-CIS Fraud Detection** dataset from Kaggle.
2. Extract the CSV files into an `ieee-fraud-detection/` folder inside the project root.

## Usage

* **Train the model:**
  ```bash
  python src/train.py
  ```

* **Start the API:**
  ```bash
  python app/api.py
  ```

* **Launch the dashboard:**
  ```bash
  streamlit run app/dashboard.py
  ```
