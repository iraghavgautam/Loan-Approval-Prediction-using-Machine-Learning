import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from streamlit_option_menu import option_menu

# 1. Page Configuration
st.set_page_config(
    page_title="CreditWise | Enterprise Credit Analytics",
    page_icon="🟣",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
def local_css(file_name):
    if os.path.exists(file_name):
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

local_css("style.css")

# Load ML Assets with cache_resource to prevent reload latency
@st.cache_resource
def load_ml_assets():
    try:
        with open("loan_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("ohe.pkl", "rb") as f:
            ohe = pickle.load(f)
        with open("le_edu.pkl", "rb") as f:
            le_edu = pickle.load(f)
        with open("feature_names.pkl", "rb") as f:
            feature_names = pickle.load(f)
        return model, scaler, ohe, le_edu, feature_names
    except FileNotFoundError:
        st.error("ML model files are missing. Please run 'train.py' first.")
        return None, None, None, None, None

model, scaler, ohe, le_edu, feature_names = load_ml_assets()

# Helper function to predict loan eligibility and calculate local contributions
def predict_eligibility_and_attributions(input_data):
    df_input = pd.DataFrame([input_data])
    
    # 1. Label Encode Education Level
    df_input["Education_Level"] = le_edu.transform(df_input["Education_Level"])
    
    # 2. One Hot Encode categorical variables
    cols_to_ohe = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
    encoded = ohe.transform(df_input[cols_to_ohe])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(cols_to_ohe), index=df_input.index)
    df_input = pd.concat([df_input.drop(columns=cols_to_ohe), encoded_df], axis=1)
    
    # 3. Dynamic Feature Engineering
    df_input["DTI_Ratio_sq"] = df_input["DTI_Ratio"] ** 2
    df_input["Credit_Score_sq"] = df_input["Credit_Score"] ** 2
    df_input["Applicant_Income_log"] = np.log1p(df_input["Applicant_Income"])
    
    # 4. Drop Raw Original variables to match train input matrix shape (27 columns)
    X_input = df_input.drop(columns=["Credit_Score", "DTI_Ratio", "Applicant_Income"])
    X_input = X_input[feature_names]
    
    # 5. Fit Scale Matrix
    X_input_scaled = scaler.transform(X_input)
    
    # 6. Model Scoring
    prediction = model.predict(X_input_scaled)[0]
    probability = model.predict_proba(X_input_scaled)[0][1]
    
    # Calculate log-odds local contribution weights
    coefs = model.coef_[0]
    contributions = {}
    for i, col in enumerate(feature_names):
        contributions[col] = coefs[i] * X_input_scaled[0][i]
        
    return prediction, probability, contributions

# 2. Navigation Sidebar
st.sidebar.markdown(
    """
    <div style="text-align: center; margin-bottom: 25px;">
        <h2 style="color: #ffffff; font-weight: 800; letter-spacing: 1px; margin-bottom: 5px;">Credit<span style="color:#8A5CF6;">Wise</span></h2>
        <p style="color: #94a3b8; font-size: 13px;">Enterprise Credit Analytics</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

# Page list options without emojis
page_list = ["Dashboard Overview", "Instant Underwriter Sandbox", "Explainable AI (XAI) Panel"]

# Initialize page_selection in session state if not present
if "page_selection" not in st.session_state:
    st.session_state.page_selection = "Dashboard Overview"

# Clean legacy page states
if st.session_state.page_selection not in page_list:
    st.session_state.page_selection = "Dashboard Overview"

# Find default index
try:
    default_idx = page_list.index(st.session_state.page_selection)
except ValueError:
    default_idx = 0

st.sidebar.markdown(
    """
    <div style="margin-top: 5px; margin-bottom: 10px;">
        <p style="color: #64748b; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 5px;">Navigate Portal</p>
    </div>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    selected = option_menu(
        menu_title=None,
        options=page_list,
        icons=["house", "sliders", "shield-check"],
        menu_icon=None,
        default_index=default_idx,
        styles={
            "container": {"padding": "0px !important", "background-color": "#121214"},
            "icon": {"color": "#a78bfa", "font-size": "16px"}, 
            "nav-link": {
                "font-size": "14px", 
                "text-align": "left", 
                "margin": "0px", 
                "--hover-color": "rgba(138, 92, 246, 0.15)", 
                "color": "#94a3b8"
            },
            "nav-link-selected": {"background-color": "#8A5CF6", "color": "#ffffff"},
        }
    )

if selected != st.session_state.page_selection:
    st.session_state.page_selection = selected
    st.rerun()

page = st.session_state.page_selection
st.sidebar.markdown("---")

# Header container
st.markdown(
    """
    <div class="nav-container">
        <div class="logo-text" style="display: flex; align-items: center;">
            <span style="margin-right: 10px;">🟣</span>
            <span>CreditWise</span>
        </div>
        <div style="color: #94a3b8; font-weight: 500; font-size: 14px;">
            Fintech Portal v3.0 &nbsp;|&nbsp; Secured &nbsp;🔒
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# STATE A: DASHBOARD OVERVIEW
if page == "Dashboard Overview":
    st.markdown(
        """
        <div class="animate-fade-in" style="max-width: 900px; margin: 0 auto; text-align: center; padding: 40px 0;">
            <p style="color: #8A5CF6; font-weight: 600; font-size: 14px; text-transform: uppercase; letter-spacing: 2px; margin-bottom: 12px;">Enterprise Credit Analytics</p>
            <h1 class="hero-title" style="font-size: 56px; line-height: 1.15; font-weight: 800; background: linear-gradient(135deg, #ffffff 40%, #a78bfa 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 24px;">Predict Loan Eligibility in Seconds with AI.</h1>
            <p class="hero-subtitle" style="font-size: 18px; color: #a1a1aa; line-height: 1.6; margin-bottom: 35px;">
                CreditWise uses state-of-the-art machine learning models to instantly evaluate loan applicant risk profiles, financial metrics, and collateral values. Get automated banking decisions and explainable risk attribution reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Centered CTA Button
    col_btn_l, col_btn_c, col_btn_r = st.columns([1, 0.8, 1])
    with col_btn_c:
        if st.button("Predict Eligibility Now ➔", type="primary", use_container_width=True):
            st.session_state.page_selection = "Instant Underwriter Sandbox"
            st.rerun()
            
    # Statistics Bar
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="stats-grid animate-fade-in">
            <div class="metric-card">
                <div class="metric-value">87.0%</div>
                <div class="metric-label">Prediction Accuracy</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">&lt; 0.5s</div>
                <div class="metric-label">Decision Speed</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">20+</div>
                <div class="metric-label">Risk Features Scanned</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">100%</div>
                <div class="metric-label">GDPR Compliant & Safe</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# STATE B: INSTANT UNDERWRITER SANDBOX
elif page == "Instant Underwriter Sandbox":
    st.markdown("<h2 style='text-align: center; margin-bottom: 30px;'>Risk Assessment Sandbox</h2>", unsafe_allow_html=True)
    
    if model is None:
        st.warning("Model resources failed to load. Sandbox is inactive.")
    else:
        with st.form("underwriter_form"):
            col_prof, col_fin, col_risk = st.columns(3, gap="large")
            
            with col_prof:
                st.markdown("<h4 style='color: #8A5CF6;'>👤 Profile Metrics</h4>", unsafe_allow_html=True)
                age = st.number_input("Age (Years)", min_value=18, max_value=100, value=35)
                dependents = st.number_input("Dependents Count", min_value=0, max_value=10, value=1)
                education_level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
                marital_status = st.selectbox("Marital Status", ["Married", "Single"])
                gender = st.selectbox("Gender", ["Male", "Female"])
                employment_status = st.selectbox("Employment Status", ["Salaried", "Self-employed", "Unemployed"])
                employer_category = st.selectbox("Employer Category", ["Private", "Government", "MNC", "Business", "Unemployed"])
                
            with col_fin:
                st.markdown("<h4 style='color: #8A5CF6;'>💰 Financial Assets</h4>", unsafe_allow_html=True)
                app_income = st.number_input("Applicant Monthly Income ($)", min_value=1000, max_value=50000, value=7500)
                coapp_income = st.number_input("Co-Applicant Monthly Income ($)", min_value=0, max_value=30000, value=1500)
                savings = st.number_input("Savings Balance ($)", min_value=0, max_value=500000, value=12000)
                collateral = st.number_input("Collateral Value ($)", min_value=0, max_value=1000000, value=25000)
                
            with col_risk:
                st.markdown("<h4 style='color: #8A5CF6;'>🛡️ Credit Risk Factors</h4>", unsafe_allow_html=True)
                credit_score = st.slider("FICO Credit Bureau Score", min_value=300, max_value=900, value=680)
                existing_loans = st.slider("Existing Loans Count", min_value=0, max_value=10, value=1)
                dti_ratio = st.slider("Raw Debt-to-Income (DTI) Ratio", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
                loan_amount = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=1000000, value=30000)
                loan_term = st.number_input("Loan Term (Months)", min_value=6, max_value=120, value=48)
                loan_purpose = st.selectbox("Loan Purpose", ["Personal", "Car", "Business", "Home", "Education"])
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
                
            st.markdown("<br>", unsafe_allow_html=True)
            submit_btn = st.form_submit_button("Run Underwriting Risk Assessment", type="primary", use_container_width=True)
            
        if submit_btn:
            # Construct raw input dictionary matching feature pipelines
            inputs = {
                "Applicant_Income": float(app_income),
                "Coapplicant_Income": float(coapp_income),
                "Employment_Status": employment_status,
                "Age": float(age),
                "Marital_Status": marital_status,
                "Dependents": float(dependents),
                "Credit_Score": float(credit_score),
                "Existing_Loans": float(existing_loans),
                "DTI_Ratio": float(dti_ratio),
                "Savings": float(savings),
                "Collateral_Value": float(collateral),
                "Loan_Amount": float(loan_amount),
                "Loan_Term": float(loan_term),
                "Loan_Purpose": loan_purpose,
                "Property_Area": property_area,
                "Education_Level": education_level,
                "Gender": gender,
                "Employer_Category": employer_category
            }
            
            with st.spinner("Processing decision matrix..."):
                pred, prob, contributions = predict_eligibility_and_attributions(inputs)
                
            # Store in session state for cross-tab persistence
            st.session_state.last_prediction = pred
            st.session_state.last_probability = prob
            st.session_state.last_contributions = contributions
            st.session_state.last_applicant_name = "Applicant Risk Evaluation"
            
            # Display decision banner
            if pred == 1:
                st.markdown(
                    f"""
                    <div style="background-color: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.4); border-radius: 12px; padding: 24px; margin-top: 25px;" class="animate-fade-in">
                        <h3 style="color: #10B981; margin: 0 0 10px 0; font-weight: 700;">✅ Institution Decision: APPROVED</h3>
                        <p style="color: #A1A1AA; margin: 0 0 15px 0; font-size: 14px;">The application satisfies all creditworthiness baselines. Automated verification complete.</p>
                        <div style="font-size: 18px; font-weight: 600; color: #10B981;">
                            Probability Safety Index: <span style="font-family: monospace;">{prob * 100:.1f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div style="background-color: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.4); border-radius: 12px; padding: 24px; margin-top: 25px;" class="animate-fade-in">
                        <h3 style="color: #EF4444; margin: 0 0 10px 0; font-weight: 700;">❌ Institution Decision: REFERRED / DENIED</h3>
                        <p style="color: #A1A1AA; margin: 0 0 15px 0; font-size: 14px;">The risk profile exceeds standard risk appetite threshold guidelines. Manual review referred.</p>
                        <div style="font-size: 18px; font-weight: 600; color: #EF4444;">
                            Variance Risk Index: <span style="font-family: monospace;">{(1 - prob) * 100:.1f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
            st.success("Assessment stored. Navigate to the XAI Panel to inspect factor attributions.")

# STATE C: EXPLAINABLE AI (XAI) & TRANSPARENCY PANEL
elif page == "Explainable AI (XAI) Panel":
    st.markdown("<h2 style='text-align: center; margin-bottom: 30px;'>Risk Factor Attribution Panel</h2>", unsafe_allow_html=True)
    
    if "last_prediction" not in st.session_state:
        st.markdown(
            """
            <div style="text-align: center; padding: 40px; background: rgba(255, 255, 255, 0.02); border: 1px dashed rgba(138, 92, 246, 0.2); border-radius: 12px; margin-top: 20px;">
                <h4 style="color: #FFFFFF; margin-bottom: 10px;">No Active Metrics Loaded</h4>
                <p style="color: #A1A1AA; font-size: 14px;">Please complete a simulation run in the <strong>Instant Underwriter Sandbox</strong> tab first to view mathematical risk attributions.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        pred = st.session_state.last_prediction
        prob = st.session_state.last_probability
        contributions = st.session_state.last_contributions
        applicant_name = st.session_state.last_applicant_name
        
        dec_color = "#10B981" if pred == 1 else "#EF4444"
        dec_str = "APPROVED" if pred == 1 else "REFERRED/DENIED"
        
        st.markdown(
            f"""
            <div style="background-color: rgba(255,255,255,0.02); border-left: 4px solid {dec_color}; border-radius: 4px; padding: 16px 20px; margin-bottom: 30px;">
                <span style="color: #A1A1AA; font-size: 13px; text-transform: uppercase; font-weight: 600; letter-spacing: 0.5px;">Active Decision Context</span>
                <h4 style="margin: 5px 0 0 0; color: #FFFFFF;">Evaluation Path: <span style="color: {dec_color}; font-weight: 700;">{dec_str}</span> (Probability Score: {prob * 100:.1f}%)</h4>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        friendly_names = {
            "Credit_Score_sq": "Credit Score Impact",
            "DTI_Ratio_sq": "Debt-to-Income (DTI) Drag",
            "Applicant_Income_log": "Income Scale Benefit",
            "Savings": "Financial Reserves",
            "Loan_Amount": "Loan Principal Size",
            "Coapplicant_Income": "Co-Signer Support",
            "Collateral_Value": "Collateral Asset Coverage",
            "Age": "Applicant Age Factor",
            "Existing_Loans": "Active Debt Load",
            "Loan_Term": "Loan Duration Drag"
        }
        
        contrib_df = pd.DataFrame([
            {"Component": friendly_names.get(col, col.replace("_", " ")), "Contribution": val}
            for col, val in contributions.items()
            if col in friendly_names
        ])
        contrib_df["AbsVal"] = contrib_df["Contribution"].abs()
        contrib_df = contrib_df.sort_values(by="AbsVal", ascending=True)
        contrib_df["Color"] = contrib_df["Contribution"].apply(lambda x: "#10b981" if x >= 0 else "#ef4444")
        
        st.markdown("<h4>Mathematical Risk Attribution Chart</h4>", unsafe_allow_html=True)
        st.markdown("<p style='font-size: 14px; margin-bottom: 20px;'>Attribution shows the relative mathematical contribution of each feature to the log-odds decision vector of the logistic scoring model.</p>", unsafe_allow_html=True)
        
        fig = go.Figure(go.Bar(
            x=contrib_df["Contribution"],
            y=contrib_df["Component"],
            orientation='h',
            marker_color=contrib_df["Color"],
            hovertemplate="<b>%{y}</b><br>Influence: %{x:.4f}<extra></extra>"
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#A1A1AA", 'family': "'Outfit', sans-serif"},
            xaxis=dict(
                title="Log-Odds Directional Contribution (Negative Drag vs Positive Benefit)",
                gridcolor="rgba(255,255,255,0.05)",
                zerolinecolor="rgba(255,255,255,0.2)"
            ),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(l=20, r=20, t=10, b=10),
            height=450
        )
        
        st.plotly_chart(fig, use_container_width=True)

# Centered compliance disclaimer footer
st.markdown(
    """
    <br><br><br>
    <div style="text-align: center; color: #64748b; font-size: 11px; opacity: 0.6; border-top: 1px solid rgba(255, 255, 255, 0.05); padding-top: 20px; line-height: 1.6;">
        <p style="margin: 0;">© 2026 CreditWise Intelligence Group. Sandbox simulation for institutional assessment optimization only.</p>
        <p style="margin: 4px 0 0 0;">Regulatory compliance disclaimer: Predictive risk attributions are advisory. Automated scoring architectures must align with local fair credit regulations.</p>
    </div>
    """,
    unsafe_allow_html=True
)
