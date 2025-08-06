import streamlit as st
import pandas as pd
import joblib
import os

MODEL_DIR = 'models/'
DATA_PROCESSED_DIR = 'data/processed/'

@st.cache_data(show_spinner=False)
def load_state_data(state_name):
    filename = f"{state_name.lower().replace(' ', '_')}_cleaned.csv"
    filepath = os.path.join(DATA_PROCESSED_DIR, filename)
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        st.error(f"File not found: {filepath}\nPlease verify it exists.")
        st.stop()

@st.cache_resource(show_spinner=False)
def load_model_and_encoders(state_name):
    base_name = state_name.lower().replace(' ', '_')
    model = joblib.load(os.path.join(MODEL_DIR, f'final_model_{base_name}.pkl'))
    state_le = joblib.load(os.path.join(MODEL_DIR, f'label_encoder_state_{base_name}.pkl'))
    pc_le = joblib.load(os.path.join(MODEL_DIR, f'label_encoder_pc_name_{base_name}.pkl'))
    party_le = joblib.load(os.path.join(MODEL_DIR, f'label_encoder_party_{base_name}.pkl'))
    return model, state_le, pc_le, party_le

def main():
    st.title("Lok Sabha Election Winner Prediction")

    states = ['Bihar', 'West Bengal', 'Maharashtra', 'Tamil Nadu', 'Gujarat']
    selected_state = st.selectbox("Select State", states)

    df_state = load_state_data(selected_state)
    model, state_le, pc_le, party_le = load_model_and_encoders(selected_state)

    constituencies = sorted(df_state['pc_name'].unique())
    selected_pc = st.selectbox("Select Constituency (PC Name)", constituencies)

    # Determine min and max year dynamically or with a custom max (e.g., 2030)
    year_min = max(2004, int(df_state['year'].min()))
    year_max_data = int(df_state['year'].max())
    year_max_limit = max(year_max_data, 2030)  # You can choose any upper limit here like 2030, 2034 etc.

    # Generate list of years from 2004 to year_max_limit in steps of 5
    valid_years = list(range(2004, year_max_limit + 1, 5))

    # Create a select box with valid election years, default to the latest year in valid_years
    selected_year = st.selectbox("Year of Election", valid_years, index=len(valid_years) - 1)


    # Calculate median values for numeric features for selected PC to use as defaults
    df_pc = df_state[df_state['pc_name'] == selected_pc]
    electors_median = df_pc['electors'].median() if 'electors' in df_pc else 0
    turnout_median = df_pc['turnout'].median() if 'turnout' in df_pc else 0
    margin_median = df_pc['margin'].median() if 'margin' in df_pc else 0
    margin_pct_median = df_pc['margin_%'].median() if 'margin_%' in df_pc else 0

    # Encode categorical features
    try:
        state_enc = state_le.transform([selected_state])[0]
    except ValueError:
        st.error(f"Encoding for state '{selected_state}' not found.")
        return

    try:
        pc_enc = pc_le.transform([selected_pc])[0]
    except ValueError:
        st.error(f"Encoding for constituency '{selected_pc}' not found.")
        return

    # Determine previous party encoding based on historical data prior to selected_year
    prev_party_enc = -1
    prev_winners = df_pc[df_pc['year'] < selected_year]['party_enc']
    if not prev_winners.empty:
        prev_party_enc = prev_winners.iloc[-1]

    # Prepare feature dataframe for model (order must match training)
    feature_cols = ['year', 'electors', 'turnout', 'margin', 'margin_%', 'state_enc', 'pc_name_enc', 'prev_party_enc']
    input_data = pd.DataFrame([[
        selected_year,
        electors_median,
        turnout_median,
        margin_median,
        margin_pct_median,
        state_enc,
        pc_enc,
        prev_party_enc
    ]], columns=feature_cols)

    if st.button("Predict Winner"):
        prediction_enc = model.predict(input_data)[0]
        prediction_party = party_le.inverse_transform([prediction_enc])[0]
        st.success(f"### Predicted Winning Party: {prediction_party}")

if __name__ == '__main__':
    main()
