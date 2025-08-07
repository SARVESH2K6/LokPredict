# LokPredict: Lok Sabha Constituency Party Winner Prediction

LokPredict is an interactive Streamlit web app and machine learning pipeline for predicting the winning political party in any parliamentary constituency Lok Sabha election, state by state, using historical data. It is designed to bring evidence-based predictions to researchers, journalists, political analysts, and anyone interested in Indian politics.

---

## 📖 Introduction

Indian general elections are vast, dynamic, and granular—each Lok Sabha constituency is influenced by regional history, parties, alliances, and demographics. LokPredict harnesses machine learning to bring clarity to this complexity at the constituency level, using real historical data, rigorous preprocessing, and a user-friendly interface.

---

## ⚙️ How It Works

1. **Data Collection & Preprocessing**
   - Gathers constituency-level Lok Sabha results for Bihar, West Bengal, Maharashtra, Tamil Nadu, and Gujarat.
   - Cleans the data: Corrects party/constituency names, groups minor parties as "Others", handles inconsistencies, and standardizes columns.

2. **Feature Engineering**
   - Adds engineered features such as the previous winner (lag), vote margin, turnout percentage, etc.
   - All categorical features are encoded via scikit-learn’s LabelEncoder.

3. **Model Training**
   - Trains per-state Random Forest Classifiers, balanced by party grouping.
   - Uses stratified splitting, with robust evaluation (confusion matrix, classification report).

4. **Model Saving**
   - Saves the trained model and all encoders per state as `.pkl` files.
   - Cleaned datasets are stored for app defaults.

5. **Interactive Prediction App**
   - User selects: state, constituency, and election year (starting 2004, in 5-year intervals—future years can be included).
   - All other features are auto-filled based on constituency/state medians for accessibility.
   - The UI presents the predicted party for that selection instantly.

---

## 🧑‍💻 Project Structure
LokPredict/
│
├── app/
│ └── streamlit_app.py # Main Streamlit app UI
│
├── data/
│ └── processed/
│ └── <state>cleaned.csv # Cleaned, per-state datasets for app input
│
├── models/
│ ├── final_model<state>.pkl
│ ├── label_encoder_state_<state>.pkl
│ ├── label_encoder_pc_name_<state>.pkl
│ └── label_encoder_party_<state>.pkl
│
├── notebooks/
│ └── 03_model_pipeline_<state>.ipynb # Preprocessing & training pipeline for each state
│
└── Readme.md

*Make sure to regenerate your `<state>_cleaned.csv` and encoders after any major update.*

---

## 🖥 Tech Stack

- **Python 3.8+**
- pandas, numpy
- scikit-learn
- joblib
- streamlit

To install requirements:
pip install -r requirements.txt

(To generate `requirements.txt`, use `pip freeze > requirements.txt` after installation.)

---

## 📊 App Usage

1. **Preprocess and Train:**  
   - Run each state notebook to preprocess, clean, and train the model.
   - Save the state-specific models, encoders, and cleaned CSVs.

2. **Run the Streamlit App:**
streamlit run app/streamlit_app.py

- Choose a state, constituency, and year (steps of 5 from 2004+).
- See the predicted winning party—no other knowledge required!
- Future Lok Sabha years (e.g., 2029, 2034) can be included for scenario analysis.

---

## ❓ Frequently Answered Questions

**Q: How does the model handle future years (e.g., 2029, 2034)?**  
A: If you select a future year, the app uses historical medians and previous known winners; predictions are subject to the limitations of historical trends.

**Q: What if a constituency name is missing or appears under a wrong state?**  
A: The app assumes the processed CSVs and encoders are clean. If you see mismatched constituency names (e.g., Maharashtra names under Gujarat), please correct your processed data and retrain encoders before using the app.

**Q: Why are only 5 states supported?**  
A: Karnataka and Uttar Pradesh were removed to simplify the demo. To add any other state, run the same cleaning, grouping, encoding, and modeling pipeline as for the others.

**Q: Do party splits, alliances, or candidate-specific factors affect predictions?**  
A: No—these models use only past numeric/statistical features, not candidate images, alliance changes, or demographic shifts.

**Q: Can I retrain the model with my own data?**  
A: Yes! Just follow the notebooks as templates and save your cleaned files and encoders with the same naming conventions.

---

## 🚩 Known Issues

- **Constituency Consistency:** All cleaned data and encoders must contain valid constituencies for each state. Fix any mismatches before UI deployment.
- **Data Generalization:** The model doesn't reflect new parties, breakaway factions, or major alliance changes.
- **UI Defaults:** For any unknown or future year, features are filled by median values; these are simplistic and best for scenario analysis, not firm forecasting.

---

## 🌱 Future Scope

- Add support for all Indian states and union territories.
- Integrate more advanced models (e.g., LightGBM, CatBoost, time series approaches).
- Enrich inputs with socio-economic, census, or real-time polling data for deeper prediction.
- Visual election maps and analytics dashboards.
- Simulations for turnout/candidate/party strategy changes.

---

## 🛠 Contributing

- Found an issue or have a new state’s cleaned data? Open a pull request!
- Suggestions for the app’s UX or model pipeline are always welcome on the issue tracker.

---

## 👨‍💻 Maintainer

Project by [Your Name]. For inquiries, collaboration, or feedback, open an issue on GitHub or contact via [msarvesh2k6@gmail.com].

---
