from typing import Dict
import pandas as pd
import numpy as np
import pickle
import statsmodels.api as sm


def get_google_sheets_data(spreadsheet_url):
    """Get data from google Sheets
    """
    from google.colab import auth
    import gspread
    from google.auth import default

    auth.authenticate_user()
    creds, _ = default()
    gc = gspread.authorize(creds)

    sh = gc.open_by_url(spreadsheet_url)

    worksheet = sh.sheet1

    rows = worksheet.get_all_values()

    cases = pd.DataFrame.from_records(rows[1:], columns=rows[0])
    cases = cases[cases['id'].notna() & cases['id'].str.isnumeric() & (cases['Gender_2'] != '')]

    cases['date_actioned'] = pd.to_datetime(cases['date_actioned'], errors='coerce', dayfirst=True)
    cases['rides_last_month'] = pd.to_numeric(cases['rides_last_month'], errors='coerce')
    for i in range(1,4):
        cases[f'survey_{i}_date'] = pd.to_datetime(cases[f'survey_{i}_date'], errors='coerce', dayfirst=True)
        cases[f'survey_{i}_rides'] = pd.to_numeric(cases[f'survey_{i}_rides'], errors='coerce')

    cases = cases.rename(columns={'rides_last_month': 'baseline_rides'})
    cases['location_postcode'] = pd.to_numeric(cases['location_postcode'], errors='coerce').astype(pd.Int64Dtype())

    cases['logp1_baseline_rides'] = np.log(cases['baseline_rides'] + 1)
    cases['relationship_3'] = (
        cases['Relationship_2']
        .replace(['Friend', 'Unknown', 'Guardian/staff', ''], 'Other'))
    cases['is_repair'] = pd.to_numeric(1*(cases['out_action'] == 'R - Repair'))

    cases['Geolocation'] = (
        cases['Geolocation']
        .fillna('Major Cities')
        .replace('', 'Major Cities')
        .replace(['Inner Regional', 'Outer Regional'], 'Regional'))
    cases['School Sector'] = (
        cases['School Sector']
        .replace(['Catholic', 'Independent'], 'Non-government'))

    cases['reflectors'] = (
        cases['R - Front and rear reflectors']
        + cases['RR - Rear reflector']
        + cases['FR - Front reflector'])

    cases = sm.add_constant(cases)  # useful for regressions, later

    cases['event_type'] = (
        cases['event_type']
        .astype(str)
        .replace(['Community Bike Check', 'Workplace Bike Check'], 'School/Community Bike Check'))
    replace_event_type = np.where(cases['event_type'].str.contains('One off'), 'One off', cases['event_type'])
    cases['event_type'] = replace_event_type
    for col in ['distance_to_cbd_km', 'Cycle_per_k', 'Tot_P_P', 'Median_tot_hhd_inc_weekly']:
        cases[col] = pd.to_numeric(cases[col], errors='coerce')
    cases['log_inc'] = np.log(cases['Median_tot_hhd_inc_weekly'])

    CASE_REF_COLS = [col for col in cases.columns if 'survey' not in col]
    SURVEY_WAVE_COLS = ['survey_date', 'survey_type', 'survey_has_bike', 'survey_rides']
    SURVEY_HEADER_COLS = CASE_REF_COLS + SURVEY_WAVE_COLS + ['survey_no']

    data = pd.DataFrame(columns=SURVEY_HEADER_COLS)
    for i in range(1, 4):
        has_survey = cases[f'survey_{i}_date'].notna()
        this_survey = cases[has_survey][CASE_REF_COLS + [f'survey_{i}_date', f'survey_{i}_type', f'survey_{i}_has_bike', f'survey_{i}_rides']]
        this_survey.columns = CASE_REF_COLS + SURVEY_WAVE_COLS
        this_survey['survey_no'] = i
        this_survey['survey_date'] = pd.to_datetime(this_survey['survey_date'], errors='coerce', dayfirst=True)
        if this_survey.empty:
            continue
        data = pd.concat([data, this_survey], ignore_index=True)
    data['extra_rides'] = data['survey_rides'] - data['baseline_rides']
    data['survey_has_bike'] = data['survey_has_bike'].fillna(0) != 0
    print(f"{data['survey_date'].isna().sum()} surveys are missing dates")
    invalid_survey_date = (
        (data['survey_date'] < data['date_actioned']) |
        ((data['survey_date'] - data['date_actioned']).dt.days / 365.25 > 2)
    )
    print(f"{invalid_survey_date.sum()} surveys have out-of-range dates")
    #surveys.loc[invalid_survey_date, ['survey_date', 'survey_type', 'survey_has_bike', 'survey_rides', 'extra_rides']] = pd.NA
    data = data[~invalid_survey_date]
    data['years_elapsed'] = (data['survey_date'] - data['date_actioned']).dt.days / 365.25
    data['case_id'] = data['id']
    # data = sm.add_constant(data)  # useful for regressions, later
    data['is_repair'] = data['is_repair'].astype(int)

    data = data[data['setting'] != 'Outside'].copy()
    data['time_to_survey'] = (data['survey_date'] - data['date_actioned']).dt.days / 365.25
    data = data[data['time_to_survey'] <= 2]

    repair_code_sheet = sh.worksheet("repair_code")
    rows_repair = repair_code_sheet.get_all_values()
    repair_code_df = pd.DataFrame.from_records(rows_repair[1:], columns=rows_repair[0])
    repair_codes = repair_code_df['code'].to_list()

    for rc in repair_codes:
        if rc in data.columns:
            data[rc] = pd.to_numeric(data[rc], errors='coerce').fillna(0)
        else:
            print(f"Warning: column {rc} missing")

    data = data.copy()  # defrag memory
    print(f"{len(data)} survey records")
    return {'data': data, 'cases': cases, 'repair_codes': repair_codes}


def save_data(data):
    """Save data (for offline testing)
    """
    with open('repair_codes.pkl', 'wb') as f:
        pickle.dump(data['repair_codes'], f)
    data['data'].to_pickle('surveydata.pkl')
    data['cases'].to_pickle('cases.pkl')


def load_data():
    """Load data (for offline testing)
    """
    data = pd.read_pickle('surveydata.pkl')
    cases = pd.read_pickle('cases.pkl')
    print(f"Loaded {len(data)} survey records")
    with open('repair_codes.pkl', 'rb') as f:
        repair_codes = pickle.load(f)
    cases['is_train'] = cases['survey_1_rides'].notna()
    return {'data': data, 'cases': cases, 'repair_codes': repair_codes}


def export_data_to_google_sheets(data: Dict[str, pd.DataFrame], spreadsheet_url: str, worksheet_prefix: str):
    from google.colab import auth
    from google.auth import default
    import gspread
    from gspread_dataframe import set_with_dataframe

    auth.authenticate_user()
    creds, _ = default()
    gc = gspread.authorize(creds)

    spreadsheet = gc.open_by_url(spreadsheet_url)
    for name, data in data.items():
        frame = data.copy()
        frame.reset_index(inplace=True)
        sheet_name = f"{worksheet_prefix}{name}"
        try:
            worksheet = spreadsheet.worksheet(sheet_name)
        except gspread.WorksheetNotFound:
            worksheet = spreadsheet.add_worksheet(title=sheet_name, rows=len(data)+1, cols=data.shape[1])

        set_with_dataframe(worksheet, frame)
        print(f"Wrote {len(data)} rows to {sheet_name}")
    print("Done.")
