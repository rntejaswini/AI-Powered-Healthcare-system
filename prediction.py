# =========================================================
# Import Required Libraries
# =========================================================
import pickle
import streamlit as st
from streamlit_option_menu import option_menu
from datetime import datetime
import pandas as pd
import requests
import os

# =========================================================
# Safe model loader and Load saved ML models
# =========================================================
def load_model_safe(path):
    try:
        if os.path.exists(path):
            return pickle.load(open(path, "rb"))
    except Exception:
        pass
    return None

diabetes_model = load_model_safe('diabetes_model.sav')
heart_disease_model = load_model_safe('heart_disease_model.sav')
parkinsons_model = load_model_safe('parkinsons_model.sav')

# =========================================================
# Helper: load dataset means for quick-predict defaults
# =========================================================
def load_means(csv_path, expected_cols=None):
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            if expected_cols:
                present = [c for c in expected_cols if c in df.columns]
                means = df[present].mean().to_dict()
            else:
                means = df.mean().to_dict()
            return {k: float(v) for k, v in means.items()}
        except Exception:
            return {}
    return {}
diabetes_cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
heart_cols = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
parkinsons_cols = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)',
    'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)',
    'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR',
    'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
]

diab_means = load_means('diabetes.csv', diabetes_cols)
heart_means = load_means('heart.csv', heart_cols)
parkinsons_means = load_means('parkinsons.csv', parkinsons_cols)

default_diab = {'Pregnancies':0.0, 'Glucose':120.0, 'BloodPressure':70.0, 'SkinThickness':20.0,
                'Insulin':79.0, 'BMI':28.0, 'DiabetesPedigreeFunction':0.47, 'Age':33.0}
default_heart = {'age':54.0,'sex':1.0,'cp':1.0,'trestbps':130.0,'chol':246.0,'fbs':0.0,'restecg':1.0,
                 'thalach':150.0,'exang':0.0,'oldpeak':1.0,'slope':1.0,'ca':0.0,'thal':2.0}
default_parkinsons = {k: 0.0 for k in parkinsons_cols}
default_parkinsons.update({'MDVP:Fo(Hz)':170.0, 'NHR':0.02, 'HNR':15.0})

for k, v in default_diab.items():
    diab_means.setdefault(k, float(v))
for k, v in default_heart.items():
    heart_means.setdefault(k, float(v))
for k, v in default_parkinsons.items():
    parkinsons_means.setdefault(k, float(v))

def build_diabetes_input(glucose, bmi):
    return [
        float(diab_means.get('Pregnancies',0.0)),
        float(glucose),
        float(diab_means.get('BloodPressure',70.0)),
        float(diab_means.get('SkinThickness',20.0)),
        float(diab_means.get('Insulin',79.0)),
        float(bmi),
        float(diab_means.get('DiabetesPedigreeFunction',0.47)),
        float(diab_means.get('Age',33.0))
    ]

def build_heart_input(age_i, chol_i):
    return [
        float(age_i),
        float(heart_means.get('sex',1.0)),
        float(heart_means.get('cp',1.0)),
        float(heart_means.get('trestbps',130.0)),
        float(chol_i),
        float(heart_means.get('fbs',0.0)),
        float(heart_means.get('restecg',1.0)),
        float(heart_means.get('thalach',150.0)),
        float(heart_means.get('exang',0.0)),
        float(heart_means.get('oldpeak',1.0)),
        float(heart_means.get('slope',1.0)),
        float(heart_means.get('ca',0.0)),
        float(heart_means.get('thal',2.0))
    ]

def build_parkinsons_input(mdvp_fo, nhr):
    vals = [float(parkinsons_means.get(c, 0.0)) for c in parkinsons_cols]
    if 'MDVP:Fo(Hz)' in parkinsons_cols:
        vals[parkinsons_cols.index('MDVP:Fo(Hz)')] = float(mdvp_fo)
    if 'NHR' in parkinsons_cols:
        vals[parkinsons_cols.index('NHR')] = float(nhr)
    return vals

# =========================================================
# Helper: display graph after prediction
# =========================================================
def display_prediction_graph(disease_name: str, model, input_vector):
    """
    Uses predict_proba when available, otherwise falls back to predict.
    Displays a bar chart (No disease vs Disease) and a status message.
    """
    prob = None
    if model is not None:
        try:
            if hasattr(model, "predict_proba"):
                p = model.predict_proba([input_vector])[0]
                if len(p) > 1:
                    prob = float(p[1])
        except Exception:
            prob = None

        if prob is None:
            try:
                pred = model.predict([input_vector])[0]
                prob = 1.0 if int(pred) == 1 else 0.0
            except Exception:
                prob = None

    if prob is None:
        st.warning("Model unavailable or prediction failed.")
        return

    df = pd.DataFrame({"Outcome": ["No disease", "Disease"], "Probability": [1 - prob, prob]}).set_index("Outcome")
    st.bar_chart(df)
    if prob >= 0.5:
        st.error(f"⚠ High risk — {disease_name} (estimated {prob*100:.1f}%)")
    else:
        st.success(f"✅ Low risk — {disease_name} (estimated {prob*100:.1f}%)")

# =========================================================
# Sidebar menu
# =========================================================
with st.sidebar:
    selected = option_menu(
        'AI-Powered Healthcare  Platform for Early Disease Detection',
        [
            'Diabetes Prediction',
            'Heart Disease Prediction',
            'Parkinsons Prediction',
            'Doctor Appointment (Tiptur)',
            'Medicine Reminder',
            'Ambulance Booking',
            'Disease Awareness Videos'
        ],
        icons=['activity', 'heart', 'person', 'hospital', 'pill', 'truck', 'youtube'],
        default_index=0,
        key="menu1"
    )

st.title("🏥AI-Powered Healthcare  Platform for Early Disease Detection")

# =========================================================
# Background
# =========================================================
def set_bg_from_url(url, opacity=1):
    st.markdown(
        f"""
        <style>
            body {{
                background: url('{url}') no-repeat center center fixed;
                background-size: cover;
                opacity: {opacity};
            }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg_from_url("https://images.everydayhealth.com/homepage/health-topics-2.jpg?w=768", opacity=0.875)

# =========================================================
# Diabetes Prediction
# =========================================================
if selected == 'Diabetes Prediction':
    st.subheader('Diabetes Prediction')

    mode = st.radio("Choose input mode", ["Full input (all fields)", "Quick predict (2 main inputs)"], key="diab_mode2"
    "")

    if mode == "Full input (all fields)":
        col1, col2, col3 = st.columns(3)
        with col1:
            Pregnancies = st.number_input('Number of Pregnancies', min_value=0, max_value=20, step=1, key="1" \
            "")
        with col2:
            Glucose = st.number_input('Glucose Level', min_value=0.0, value=float(diab_means.get('Glucose',120.0)), key="diab_gluc1")
        with col3:
            BloodPressure = st.number_input('Blood Pressure value', min_value=0.0, value=float(diab_means.get('BloodPressure',70.0)), key="diab_bp")
        with col1:
            SkinThickness = st.number_input('Skin Thickness value', min_value=0.0, value=float(diab_means.get('SkinThickness',20.0)), key="diab_skin")
        with col2:
            Insulin = st.number_input('Insulin Level', min_value=0.0, value=float(diab_means.get('Insulin',79.0)), key="diab_ins")
        with col3:
            BMI = st.number_input('BMI value', min_value=0.0, value=float(diab_means.get('BMI',28.0)), key="diab_bmi")
        with col1:
            DiabetesPedigreeFunction = st.number_input('Diabetes Pedigree Function value', min_value=0.0, value=float(diab_means.get('DiabetesPedigreeFunction',0.47)), key="diab_dpf1")
        with col2:
            Age = st.number_input('Age of the Person', min_value=1, max_value=120, step=1, value=int(diab_means.get('Age',33.0)), key="diab_age2"
            "")

        if st.button('Get Diabetes Test Result', key="diab_full_btn"):
            try:
                input_data = [
                    float(Pregnancies), float(Glucose), float(BloodPressure),
                    float(SkinThickness), float(Insulin), float(BMI),
                    float(DiabetesPedigreeFunction), float(Age)
                ]
                display_prediction_graph("Diabetes", diabetes_model, input_data)
            except ValueError:
                st.error("Please enter valid numeric values in all fields.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            Glucose_q = st.number_input('Glucose Level (quick)', min_value=0.0, value=float(diab_means.get('Glucose',120.0)), key="diab_q_gluc")
        with col2:
            BMI_q = st.number_input('BMI value (quick)', min_value=0.0, value=float(diab_means.get('BMI',28.0)), key="diab_q_bmi")

        if st.button('Quick Diabetes Prediction', key="diab_quick_btn"):
            try:
                input_data = build_diabetes_input(Glucose_q, BMI_q)
                display_prediction_graph("Diabetes", diabetes_model, input_data)
            except Exception:
                st.error("Prediction failed; please check inputs.")

# =========================================================
# Heart Disease Prediction
# =========================================================
if selected == 'Heart Disease Prediction':
    st.subheader('❤ Heart Disease Prediction')

    mode = st.radio("Choose input mode", ["Full input (all fields)", "Quick predict (2 main inputs)"], key="heart_mode1")

    if mode == "Full input (all fields)":
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input('Age', min_value=1, max_value=120, step=1, value=int(heart_means.get('age',54.0)), key="heart_age")
        with col2:
            sex = st.number_input('Sex (1 = Male, 0 = Female)', min_value=0, max_value=1, step=1, value=int(heart_means.get('sex',1.0)), key="heart_sex")
        with col3:
            cp = st.number_input('Chest Pain types (0-3)', min_value=0, max_value=3, step=1, value=int(heart_means.get('cp',1.0)), key="heart_cp")
        with col1:
            trestbps = st.number_input('Resting Blood Pressure', min_value=0.0, value=float(heart_means.get('trestbps',130.0)), key="heart_tbp")
        with col2:
            chol = st.number_input('Serum Cholesterol in mg/dl', min_value=0.0, value=float(heart_means.get('chol',246.0)), key="heart_chol")
        with col3:
            fbs = st.number_input('Fasting Blood Sugar > 120 mg/dl (1=True; 0=False)', min_value=0, max_value=1, step=1, value=int(heart_means.get('fbs',0.0)), key="heart_fbs")
        with col1:
            restecg = st.number_input('Resting ECG results (0-2)', min_value=0, max_value=2, step=1, value=int(heart_means.get('restecg',1.0)), key="heart_restecg")
        with col2:
            thalach = st.number_input('Max Heart Rate achieved', min_value=0.0, value=float(heart_means.get('thalach',150.0)), key="heart_thalach")
        with col3:
            exang = st.number_input('Exercise Induced Angina (1=yes; 0=no)', min_value=0, max_value=1, step=1, value=int(heart_means.get('exang',0.0)), key="heart_exang")
        with col1:
            oldpeak = st.number_input('ST depression by exercise', format="%.1f", value=float(heart_means.get('oldpeak',1.0)), key="heart_oldpeak")
        with col2:
            slope = st.number_input('Slope of the peak ST segment (0-2)', min_value=0, max_value=2, step=1, value=int(heart_means.get('slope',1.0)), key="heart_slope")
        with col3:
            ca = st.number_input('Major vessels (0-4)', min_value=0, max_value=4, step=1, value=int(heart_means.get('ca',0.0)), key="heart_ca")
        with col1:
            thal = st.number_input('Thal (1=normal; 2=fixed; 3=reversible)', min_value=1, max_value=3, step=1, value=int(heart_means.get('thal',2.0)), key="heart_thal")

        if st.button('Get Heart Disease Test Result', key="heart_full_btn"):
            try:
                input_data = [
                    float(age), float(sex), float(cp), float(trestbps),
                    float(chol), float(fbs), float(restecg), float(thalach),
                    float(exang), float(oldpeak), float(slope), float(ca), float(thal)
                ]
                display_prediction_graph("Heart Disease", heart_disease_model, input_data)
            except ValueError:
                st.error("Please enter valid numeric values in all fields.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            age_q = st.number_input('Age (quick)', min_value=1, max_value=120, step=1, value=int(heart_means.get('age',54.0)), key="heart_q_age")
        with col2:
            chol_q = st.number_input('Serum Cholesterol (quick)', min_value=0.0, value=float(heart_means.get('chol',246.0)), key="heart_q_chol")

        if st.button('Quick Heart Prediction', key="heart_quick_btn"):
            try:
                input_data = build_heart_input(age_q, chol_q)
                display_prediction_graph("Heart Disease", heart_disease_model, input_data)
            except Exception:
                st.error("Prediction failed; please check inputs.")

# =========================================================
# Parkinson’s Prediction
# =========================================================
if selected == "Parkinsons Prediction":
    st.subheader("🧩 Parkinson's Disease Prediction")

    mode = st.radio("Choose input mode", ["Full input (all fields)", "Quick predict (2 main inputs)"], key="parkinsons_mode")

    if mode == "Full input (all fields)":
        fields = [
            'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)',
            'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)',
            'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR',
            'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
        ]
        inputs = [st.text_input(f, value=str(parkinsons_means.get(f, "")), key=f"par_{i}") for i, f in enumerate(fields)]

        if st.button("Get Parkinson's Test Result", key="parkinsons_full_btn"):
            try:
                input_data = [float(x) for x in inputs]
                display_prediction_graph("Parkinsons", parkinsons_model, input_data)
            except ValueError:
                st.error("Please enter valid numeric values in all fields.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            mdvp_fo_q = st.number_input('MDVP:Fo(Hz) (quick)', value=float(parkinsons_means.get('MDVP:Fo(Hz)',170.0)), key="par_q_fo")
        with col2:
            nhr_q = st.number_input('NHR (quick)', value=float(parkinsons_means.get('NHR',0.02)), key="par_q_nhr")

        if st.button("Quick Parkinson's Prediction", key="parkinsons_quick_btn"):
            try:
                input_data = build_parkinsons_input(mdvp_fo_q, nhr_q)
                display_prediction_graph("Parkinsons", parkinsons_model, input_data)
            except Exception:
                st.error("Prediction failed; please check inputs.")

# =========================================================
# Doctor Appointment (Tiptur)
# =========================================================
if selected == "Doctor Appointment (Tiptur)":
    st.subheader("📅 Book a Doctor Appointment")

    if "appointments" not in st.session_state:
        st.session_state.appointments = []

    hospitals = {
        "Government Hospital Tiptur": {"lat": 13.2606, "lon": 76.4775, "doctor_contact": "+919876543210"},
        "SNR Hospital": {"lat": 13.2625, "lon": 76.4820, "doctor_contact": "+919812345678"},
        "Vinayaka Hospital": {"lat": 13.2575, "lon": 76.4750, "doctor_contact": "+919800000111"},
    }

    with st.form("appointment_form_tiptur", clear_on_submit=True):
        patient_name = st.text_input("Patient Name")
        contact_number = st.text_input("Contact Number (10 digits)")
        hospital_name = st.selectbox("🏥 Choose Hospital", list(hospitals.keys()))
        doctor = st.selectbox("👨‍⚕ Choose Doctor", [
            "Dr. Kumar - General Physician",
            "Dr. Prasad - Cardiologist",
            "Dr. Anitha - Pediatrician"
        ])
        date = st.date_input("Select Date", min_value=datetime.today())
        time = st.time_input("Select Time")

        submitted = st.form_submit_button("Confirm Appointment")

        if submitted:
            if not patient_name or not contact_number.isdigit() or len(contact_number) != 10:
                st.error("⚠ Please enter valid details.")
            else:
                new_appt = {
                    "patient": patient_name, "contact": contact_number,
                    "hospital": hospital_name, "doctor": doctor,
                    "date": str(date), "time": str(time),
                    "lat": hospitals[hospital_name]["lat"], "lon": hospitals[hospital_name]["lon"]
                }
                st.session_state.appointments.append(new_appt)
                st.success(f"✅ Appointment booked for {patient_name} with {doctor} at {hospital_name} on {date} {time}")

    st.subheader("📋 Appointments List")
    if st.session_state.appointments:
        df = pd.DataFrame(st.session_state.appointments)
        st.dataframe(df)
        st.map(df[['lat', 'lon']])
    else:
        st.info("No appointments booked yet.")

# =========================================================
# Medicine Reminder
# =========================================================
if selected == "Medicine Reminder":
    st.title("💊 Medicine Reminder System")

    if "medicine_reminders" not in st.session_state:
        st.session_state.medicine_reminders = []

    st.info("Set reminders to help patients take their medicines on time!")

    with st.form("medicine_reminder_form", clear_on_submit=True):
        patient_name = st.text_input("👤 Patient Name")
        contact_number = st.text_input("📞 Patient Mobile Number (with country code, e.g., +91...)")
        medicine_name = st.text_input("💊 Medicine Name")
        dosage = st.text_input("💉 Dosage (e.g., 1 tablet)")
        frequency = st.selectbox("⏰ Frequency", ["Once a day", "Twice a day", "Thrice a day"])
        reminder_time = st.time_input("🕒 Reminder Time")
        reminder_date = st.date_input("📅 Reminder Date", min_value=datetime.today().date())
        submit_reminder = st.form_submit_button("Set Reminder")

        if submit_reminder:
            if not patient_name or not contact_number or not medicine_name:
                st.error("⚠ Please fill all required fields.")
            else:
                reminder = {
                    "patient": patient_name,
                    "contact": contact_number,
                    "medicine": medicine_name,
                    "dosage": dosage,
                    "frequency": frequency,
                    "time": str(reminder_time),
                    "date": str(reminder_date),
                }
                st.session_state.medicine_reminders.append(reminder)
                st.success(f"✅ Reminder set for {patient_name} to take {medicine_name} at {reminder_time} on {reminder_date}")

    st.subheader("📋 Active Medicine Reminders")
    if st.session_state.medicine_reminders:
        df = pd.DataFrame(st.session_state.medicine_reminders)
        st.dataframe(df)
    else:
        st.info("No active reminders yet.")

# =========================================================
# Ambulance Booking
# =========================================================
if selected == "Ambulance Booking":
    st.subheader("🚑 Ambulance Booking System")

    if "ambulances" not in st.session_state:
        st.session_state.ambulances = [
            {"id": "AMB001", "available": True, "equipment": ["Oxygen", "Ventilator"], "driver_contact": "+919812341234"},
            {"id": "AMB002", "available": True, "equipment": ["First Aid Kit"], "driver_contact": "+919876543219"},
            {"id": "AMB003", "available": True, "equipment": ["Oxygen", "Defibrillator"], "driver_contact": "+919700000222"},
        ]

    if "ambulance_bookings" not in st.session_state:
        st.session_state.ambulance_bookings = []

    with st.form("ambulance_form"):
        patient_name = st.text_input("Patient Name")
        contact_number = st.text_input("Contact Number")
        severity = st.selectbox("Severity", ["Critical", "Moderate", "Low"])
        required_equipment = st.multiselect("Required Equipment", ["Oxygen", "Ventilator", "Defibrillator", "First Aid Kit"])
        hospital = st.text_input("Destination Hospital")
        submit = st.form_submit_button("Book Ambulance")

        if submit:
            if not patient_name or not contact_number or not hospital:
                st.error("⚠ Please fill all fields.")
            else:
                allocated = None
                for amb in st.session_state.ambulances:
                    if amb["available"] and all(eq in amb["equipment"] for eq in required_equipment):
                        allocated = amb
                        break
                if allocated:
                    allocated["available"] = False
                    booking = {
                        "patient": patient_name, "contact": contact_number,
                        "severity": severity, "hospital": hospital,
                        "ambulance_id": allocated["id"], "equipment": required_equipment,
                        "date": datetime.now().strftime("%Y-%m-%d %H:%M")
                    }
                    st.session_state.ambulance_bookings.append(booking)
                    st.success(f"✅ Ambulance {allocated['id']} booked successfully!")

    st.subheader("📊 Booking History")
    if st.session_state.ambulance_bookings:
        st.dataframe(st.session_state.ambulance_bookings)
    else:
        st.info("No ambulance bookings yet.")

# =========================================================
# Disease Awareness Videos (YouTube API)
# =========================================================
if selected == 'Disease Awareness Videos':
    st.subheader("🎥 Disease Awareness - YouTube Video Search")


    YOUTUBE_API_KEY = "AIzaSyDXJCgq_5ZmQyPLKAozjWC4etG_W-l4LD0"  # Replace here safely

    def fetch_youtube_videos(query, max_results=5):
        url = f"https://www.googleapis.com/youtube/v3/search?part=snippet&maxResults={max_results}&q={query}&type=video&key={YOUTUBE_API_KEY}"
        res = requests.get(url)
        return res.json().get("items", []) if res.status_code == 200 else []

    search_query = st.text_input("🔍 Enter disease name", placeholder="e.g. Diabetes, Heart Disease")

    if st.button("Search Videos"):
        if not search_query.strip():
            st.warning("Please enter a disease name.")
        else:
            with st.spinner("Fetching YouTube videos..."):
                videos = fetch_youtube_videos(search_query)
                if videos:
                    for v in videos:
                        vid_id = v["id"]["videoId"]
                        title = v["snippet"]["title"]
                        channel = v["snippet"]["channelTitle"]
                        st.markdown(f"### 🎬 {title}")
                        st.write(f"📺 Channel: {channel}")
                        st.video(f"https://www.youtube.com/watch?v={vid_id}")
                        st.markdown("---")
                else:
                    st.warning("No videos found.")