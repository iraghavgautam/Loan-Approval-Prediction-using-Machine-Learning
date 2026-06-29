# 🟣 CreditWise: AI-Powered Loan Approval System

CreditWise is a modern, premium digital banking application designed to instantly evaluate loan applicant eligibility using advanced machine learning. Instead of waiting for days, users receive immediate credit approval indexes, risk diagnostics, and actionable recommendations.

![CreditWise Logo](assets/logo.png)

## 💎 Features & Portal Layout

1. **🏠 Landing Hero Page**:
   - Modern digital banking hero section with an immersive AI-themed financial illustration.
   - Live KPI dashboard displaying platform accuracy (87%), calculation speed (<0.5s), and GDPR safety.
   - Sleek dark theme using deep purple accents and neon glow components.
   
2. **📊 Platform & How It Works**:
   - Translucent glassmorphism cards detailing platform features (Instant Assessment, AI Classifier, GDPR Safe).
   - Step-by-step interactive timeline explaining applicant data ingestion, preprocessing, training, and report compilation.

3. **💳 Decision Portal & Eligibility Form**:
   - Responsive two-column form capturing personal details (Age, Gender, Marital Status), stability metrics (FICO Score, DTI, savings, income), and requested loan specifications.
   - Smooth validation and instant prediction scoring.
   
4. **📈 Results Dashboard**:
   - Large Approved/Declined outcome cards with color-coded alerts (Emerald Green / Crimson Red).
   - Interactive Circular Gauge chart showing predicted approval probability.
   - Custom horizontal bar chart visualizing the relative influence of key financial drivers.
   - Actionable risk status logs and personalized credit health suggestions.
   - Dynamic report generator with a download button for off-line `.txt` reports.

---

## 🛠️ Technology & ML Pipeline

- **Frontend**: Streamlit + Custom HSL HTML/CSS (Glassmorphism & Outfit Typography).
- **Interactive Visuals**: Plotly Express & Graph Objects.
- **Model Engine**: Scikit-Learn Logistic Regression (selected for robust 87% Accuracy and F1-score balance).
- **Preprocessing**: Imputation (mean/mode), Categorical One-Hot Encoding (drop-first), Label Encoding, standard scaling (`StandardScaler`).
- **Feature Engineering**: Squaring of non-linear variables (`Credit_Score_sq`, `DTI_Ratio_sq`) and logarithmic normalization of income scales (`Applicant_Income_log`).

---

## 🚀 Running Locally

Follow these quick commands to spin up the portal:

### 1. Install Dependencies
Make sure you have python installed. Run in your terminal:
```bash
pip install -r requirements.txt
```

### 2. (Optional) Train & Serialize Model
To train the classifier and output updated pickles (`loan_model.pkl`, `scaler.pkl`, `ohe.pkl`, etc.):
```bash
python train.py
```

### 3. Launch Streamlit Server
Launch the local fintech web server:
```bash
streamlit run app.py
```
Open the printed localhost URL in your browser to view the application.
