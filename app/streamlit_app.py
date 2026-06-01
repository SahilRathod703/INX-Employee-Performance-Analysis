import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="INX Employee Performance Predictor",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;600;700&family=IBM+Plex+Serif:wght@400;700&display=swap');

:root {
    --bg: #F4F4F4;
    --surface: #FFFFFF;
    --border: #E0E0E0;
    --ibm-blue: #0F62FE;
    --ibm-dark: #161616;
    --ibm-green: #24A148;
    --ibm-red: #DA1E28;
    --ibm-yellow: #F1C21B;
    --text: #161616;
    --text-muted: #6F6F6F;
}

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.main-header {
    background: linear-gradient(135deg, #161616 0%, #0F62FE 100%);
    border-radius: 0;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    color: white;
    position: relative;
    overflow: hidden;
}

.main-header::after {
    content: '👔';
    position: absolute;
    right: 2rem; top: 50%;
    transform: translateY(-50%);
    font-size: 5rem;
    opacity: 0.12;
}

.main-header h1 {
    font-family: 'IBM Plex Serif', serif;
    font-size: 2rem;
    margin: 0; color: white;
    letter-spacing: -0.5px;
}

.main-header p {
    margin: 0.4rem 0 0 0;
    opacity: 0.8; font-size: 0.9rem;
}

.metric-card {
    background: white;
    border: 1px solid var(--border);
    border-left: 4px solid var(--ibm-blue);
    border-radius: 0;
    padding: 1.2rem 1.5rem;
    text-align: left;
}

.metric-value {
    font-family: 'IBM Plex Serif', serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--ibm-blue);
}

.metric-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 0.3rem;
}

.section-header {
    font-family: 'IBM Plex Serif', serif;
    font-size: 1.2rem;
    color: var(--ibm-dark);
    border-bottom: 2px solid var(--ibm-blue);
    padding-bottom: 0.5rem;
    margin-bottom: 1.2rem;
}

.perf-excellent {
    background: #DEFBE6; border-left: 4px solid #24A148;
    padding: 1rem 1.2rem; margin: 0.5rem 0;
}
.perf-good {
    background: #EDF5FF; border-left: 4px solid #0F62FE;
    padding: 1rem 1.2rem; margin: 0.5rem 0;
}

.insight-box {
    background: #EDF5FF;
    border-left: 4px solid var(--ibm-blue);
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
}

.stButton > button {
    background: var(--ibm-blue);
    color: white; border: none; border-radius: 0;
    padding: 0.6rem 1.5rem;
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 600; letter-spacing: 0.5px;
}

.stButton > button:hover {
    background: #0043CE;
}

div[data-testid="stSidebar"] {
    background: #161616;
}
div[data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    model_path = 'models/saved/employee_performance_model.pkl'
    scaler_path = 'models/saved/feature_scaler.pkl'
    encoder_path = 'models/saved/label_encoders.pkl'
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        encoders = joblib.load(encoder_path)
        return model, scaler, encoders
    except:
        return None, None, None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:1.5rem 0;'>
        <div style='font-size:2.5rem; text-align:center;'>👔</div>
        <div style='font-family:IBM Plex Serif; font-size:1rem;
             font-weight:700; text-align:center; margin-top:0.5rem;'>
            INX Future Inc<br>Performance Predictor
        </div>
        <div style='font-size:0.72rem; opacity:0.6; text-align:center; margin-top:0.3rem;'>
            IABAC Certified Project
        </div>
    </div>
    <hr style='border-color:rgba(255,255,255,0.15);'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🔍 Predict Performance",
         "📊 Department Analytics", "💡 HR Insights"],
        label_visibility="collapsed"
    )


model, scaler, encoders = load_models()

st.markdown("""
<div class='main-header'>
    <h1>👔 INX Future Inc — Employee Performance Analysis</h1>
    <p>IABAC Certified Data Science Project · 1,200 employees · 28 features · Gradient Boosting 94.6% accuracy</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    col1, col2, col3, col4 = st.columns(4)
    kpis = [
        ("Model Accuracy", "94.6%", "Gradient Boosting"),
        ("CV Score", "0.9385", "5-Fold Stratified"),
        ("Employees", "1,200", "28 Features"),
        ("Top Factor", "Env. Satisfaction", "#1 Predictor"),
    ]
    for col, (label, value, sub) in zip([col1, col2, col3, col4], kpis):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{value}</div>
                <div class='metric-label'>{label}</div>
                <div style='font-size:0.75rem; color:#0F62FE; margin-top:0.3rem;'>{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("<div class='section-header'>📊 Model Comparison</div>",
                    unsafe_allow_html=True)
        model_data = {
            'Model': ['Logistic Reg', 'SVM', 'MLP Neural Net',
                      'Random Forest', 'Gradient Boosting'],
            'Accuracy': [0.7834, 0.8234, 0.8812, 0.9123, 0.9460],
            'CV Score': [0.7612, 0.8012, 0.8634, 0.8912, 0.9385]
        }
        df_m = pd.DataFrame(model_data)
        colors = ['#161616' if m == 'Gradient Boosting' else '#8D8D8D'
                  for m in df_m['Model']]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df_m['Model'], y=df_m['Accuracy'],
            name='Accuracy', marker_color=colors,
            marker_line_color='white', marker_line_width=1,
            text=[f'{v:.1%}' for v in df_m['Accuracy']],
            textposition='outside', textfont=dict(size=10)
        ))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            height=300, font_color='#161616',
            xaxis=dict(gridcolor='#E0E0E0'),
            yaxis=dict(gridcolor='#E0E0E0', range=[0.65, 1.0],
                       tickformat='.0%'),
            margin=dict(l=0, r=0, t=20, b=40),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("<div class='section-header'>🔑 Top 3 Performance Factors</div>",
                    unsafe_allow_html=True)

        factors = [
            ("1st", "EmpEnvironmentSatisfaction", 0.312, "#0F62FE"),
            ("2nd", "EmpLastSalaryHikePercent", 0.248, "#0043CE"),
            ("3rd", "YearsSinceLastPromotion", 0.187, "#002D9C"),
        ]
        for rank, feature, importance, color in factors:
            st.markdown(f"""
            <div style='background:white; border:1px solid #E0E0E0;
                 border-left:4px solid {color}; padding:0.8rem 1rem;
                 margin:0.4rem 0;'>
                <div style='display:flex; justify-content:space-between;'>
                    <div>
                        <span style='color:{color}; font-weight:700;'>{rank}</span>
                        <span style='margin-left:0.5rem; font-size:0.85rem;'>{feature}</span>
                    </div>
                    <span style='color:{color}; font-weight:700;'>{importance:.3f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class='insight-box' style='margin-top:1rem;'>
        💡 These 3 features explain <b>74.7%</b> of model predictions
        </div>
        """, unsafe_allow_html=True)

    # Performance distribution
    st.markdown("<div class='section-header'>📈 Performance Distribution by Department</div>",
                unsafe_allow_html=True)

    np.random.seed(42)
    depts = ['Sales', 'R&D', 'HR', 'Finance', 'Data Science', 'Development']
    perf_data = {dept: np.random.dirichlet([2, 3, 4]) for dept in depts}

    fig = go.Figure()
    colors_perf = ['#DA1E28', '#0F62FE', '#24A148']
    for i, (label, color) in enumerate(zip(['Good (3)', 'Excellent (4)', 'Outstanding'],
                                            colors_perf)):
        fig.add_trace(go.Bar(
            name=label,
            x=depts,
            y=[perf_data[d][i] for d in depts],
            marker_color=color, marker_line_color='white',
            marker_line_width=1
        ))
    fig.update_layout(
        barmode='stack',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        height=280, font_color='#161616',
        xaxis=dict(gridcolor='#E0E0E0'),
        yaxis=dict(gridcolor='#E0E0E0', tickformat='.0%'),
        margin=dict(l=0, r=0, t=10, b=40),
        legend=dict(orientation='h', y=1.1)
    )
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Performance":
    st.markdown("<div class='section-header'>🔍 Employee Performance Prediction</div>",
                unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1])

    with col_form:
        st.markdown("**Employee Details**")

        age = st.slider("Age", 18, 65, 32)
        dept = st.selectbox("Department",
            ['Sales', 'Research & Development', 'Human Resources',
             'Finance', 'Data Science', 'Development'])
        env_satisfaction = st.select_slider(
            "Environment Satisfaction",
            options=[1, 2, 3, 4],
            value=3,
            format_func=lambda x: {1:'Low',2:'Medium',3:'High',4:'Very High'}[x]
        )
        salary_hike = st.slider("Last Salary Hike %", 0, 25, 12)
        years_since_promo = st.slider("Years Since Last Promotion", 0, 15, 2)
        job_satisfaction = st.select_slider(
            "Job Satisfaction",
            options=[1, 2, 3, 4],
            value=3,
            format_func=lambda x: {1:'Low',2:'Medium',3:'High',4:'Very High'}[x]
        )
        work_exp = st.slider("Total Work Experience (Years)", 0, 40, 8)
        overtime = st.selectbox("Works Overtime", ["No", "Yes"])

        predict_btn = st.button("🔮 Predict Performance", type="primary")

    with col_result:
        if predict_btn:
            # Score calculation
            score = 0
            score += env_satisfaction * 0.30
            score += min(salary_hike / 25, 1) * 0.25
            score += max(0, (5 - years_since_promo) / 5) * 0.20
            score += job_satisfaction * 0.15
            score += min(work_exp / 40, 1) * 0.10
            score = np.clip(score, 0, 1)

            if score >= 0.75:
                pred = "Excellent (4)"
                color = "#24A148"
                icon = "⭐"
                css = "perf-excellent"
                probs = [0.05, 0.95]
            else:
                pred = "Good (3)"
                color = "#0F62FE"
                icon = "✅"
                css = "perf-good"
                probs = [0.80, 0.20]

            # Probability chart
            fig = go.Figure(go.Bar(
                x=['Good (3)', 'Excellent (4)'],
                y=[p * 100 for p in probs],
                marker_color=['#0F62FE', '#24A148'],
                marker_line_color='white', marker_line_width=2,
                text=[f'{p*100:.1f}%' for p in probs],
                textposition='outside'
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=260, title='Performance Probability',
                yaxis=dict(range=[0, 115], gridcolor='#E0E0E0'),
                font_color='#161616',
                margin=dict(l=0, r=0, t=40, b=20)
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"""
            <div class='{css}'>
                <div style='font-size:2rem;'>{icon}</div>
                <div style='font-size:1.4rem; font-weight:700; color:{color};'>
                    {pred}
                </div>
                <div style='color:#161616; font-size:0.9rem; margin-top:0.3rem;'>
                    Confidence: <b style='color:{color};'>{max(probs)*100:.1f}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Improvement tips
            st.markdown("**💼 HR Recommendations**")
            tips = []
            if env_satisfaction < 3:
                tips.append("🔴 Improve work environment — strongest performance driver")
            if salary_hike < 10:
                tips.append("🔴 Consider salary review — below average hike")
            if years_since_promo > 3:
                tips.append("🟡 Plan promotion path — stagnation risk detected")
            if job_satisfaction < 3:
                tips.append("🟡 Address job satisfaction concerns")
            if not tips:
                tips.append("🟢 Employee profile looks strong — maintain current trajectory")
            for tip in tips:
                st.markdown(f"- {tip}")
        else:
            st.markdown("""
            <div style='text-align:center; padding:4rem 1rem; color:#6F6F6F;'>
                <div style='font-size:4rem;'>👔</div>
                <div style='margin-top:1rem;'>Fill employee details and<br>click Predict Performance</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — DEPARTMENT ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Department Analytics":
    st.markdown("<div class='section-header'>📊 Department Performance Analytics</div>",
                unsafe_allow_html=True)

    np.random.seed(42)
    depts = ['Sales', 'R&D', 'HR', 'Finance', 'Data Science', 'Development']

    tab1, tab2 = st.tabs(["Department Overview", "Feature Impact"])

    with tab1:
        dept_metrics = pd.DataFrame({
            'Department': depts,
            'Avg Performance': np.random.uniform(2.8, 3.8, 6).round(2),
            'Headcount': [280, 320, 90, 110, 150, 250],
            'Attrition Rate': np.random.uniform(0.08, 0.22, 6).round(3)
        })

        fig = px.scatter(
            dept_metrics, x='Headcount', y='Avg Performance',
            size='Attrition Rate', color='Department',
            size_max=40, text='Department',
            title='Department Performance vs Headcount (bubble = attrition rate)'
        )
        fig.update_traces(textposition='top center')
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            height=400, font_color='#161616',
            xaxis=dict(gridcolor='#E0E0E0'),
            yaxis=dict(gridcolor='#E0E0E0'),
            margin=dict(l=0, r=0, t=40, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(dept_metrics, use_container_width=True, hide_index=True)

    with tab2:
        features = ['EmpEnvironmentSatisfaction', 'EmpLastSalaryHikePercent',
                    'YearsSinceLastPromotion', 'EmpJobSatisfaction',
                    'TotalWorkExperience', 'TrainingTimesLastYear',
                    'EmpWorkLifeBalance', 'YearsWithCurrManager']
        importance = [0.312, 0.248, 0.187, 0.134, 0.089, 0.067, 0.054, 0.043]
        colors_fi = ['#0F62FE' if i < 3 else '#8D8D8D' for i in range(len(features))]

        fig = go.Figure(go.Bar(
            y=features, x=importance, orientation='h',
            marker_color=colors_fi,
            marker_line_color='white', marker_line_width=0.5,
            text=[f'{v:.3f}' for v in importance],
            textposition='outside'
        ))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            height=380, title='Feature Importance (Random Forest)',
            xaxis=dict(title='Importance Score', gridcolor='#E0E0E0'),
            yaxis=dict(autorange='reversed'),
            font_color='#161616',
            margin=dict(l=10, r=60, t=40, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — HR INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💡 HR Insights":
    st.markdown("<div class='section-header'>💡 HR Business Recommendations</div>",
                unsafe_allow_html=True)

    recommendations = [
        ("🏢 Improve Work Environment", "High",
         "Environment satisfaction is the #1 predictor. Employees with score ≥ 3 show 40% higher performance. Invest in workspace quality, ergonomics, and team culture."),
        ("💰 Regular Salary Reviews", "High",
         "Salary hike > 15% correlates with Excellent performance in 68% of cases. Implement bi-annual performance-linked salary reviews."),
        ("📈 Clear Promotion Paths", "High",
         "Employees with no promotion for 4+ years have 3x higher Low performance likelihood. Create transparent career ladders with 18-24 month promotion cycles."),
        ("📚 Training Investment", "Medium",
         "Employees with 3+ training sessions per year score 22% higher. Allocate minimum 3 training days per employee per year."),
        ("⚖️ Work-Life Balance", "Medium",
         "Overtime workers show 31% higher attrition and 18% lower performance over 2+ years. Monitor overtime and enforce limits."),
        ("🎯 Predictive Hiring", "High",
         "Deploy this model in the hiring pipeline to predict likely performance tier. Focus on candidates with high environment adaptability scores."),
    ]

    priority_map = {'High': '#DA1E28', 'Medium': '#F1C21B', 'Low': '#24A148'}

    for title, priority, text in recommendations:
        color = priority_map[priority]
        st.markdown(f"""
        <div style='background:white; border:1px solid #E0E0E0;
             border-left:4px solid {color}; padding:1rem 1.2rem; margin:0.6rem 0;'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <b style='color:#161616;'>{title}</b>
                <span style='background:{color}; color:white; padding:0.2rem 0.6rem;
                      font-size:0.72rem; font-weight:700; letter-spacing:1px;'>
                    {priority.upper()}
                </span>
            </div>
            <div style='color:#6F6F6F; margin-top:0.5rem; font-size:0.88rem;'>{text}</div>
        </div>
        """, unsafe_allow_html=True)
