import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Impact on Jobs 2030",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        color: white;
    }
    .section-header {
        color: #667eea;
        font-weight: 700;
        font-size: 1.4rem;
        border-left: 4px solid #667eea;
        padding-left: 10px;
        margin: 1rem 0;
    }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 12px;
    }
    div[data-testid="metric-container"] label {
        color: #a0aec0 !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1rem;
        font-weight: 600;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ───────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('AI_Impact_on_Jobs_2030.csv')
    df['Risk_Category'] = pd.cut(df['AI_Replacement_Risk'],
        bins=[0, 0.33, 0.66, 1.0],
        labels=['Low Risk', 'Medium Risk', 'High Risk'])
    return df

df = load_data()

# ── SIDEBAR ─────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.title("🔍 Filters")
    st.markdown("---")

    industries = ["All"] + sorted(df['Industry'].unique().tolist())
    selected_industry = st.selectbox("Industry", industries)

    countries = ["All"] + sorted(df['Country'].unique().tolist())
    selected_country = st.selectbox("Country", countries)

    risk_levels = st.multiselect(
        "Risk Category",
        options=['Low Risk', 'Medium Risk', 'High Risk'],
        default=['Low Risk', 'Medium Risk', 'High Risk']
    )

    education_levels = st.multiselect(
        "Education Level",
        options=sorted(df['Education_Level'].unique().tolist()),
        default=sorted(df['Education_Level'].unique().tolist())
    )

    salary_range = st.slider(
        "Salary Range (USD)",
        min_value=int(df['Average_Salary_USD'].min()),
        max_value=int(df['Average_Salary_USD'].max()),
        value=(int(df['Average_Salary_USD'].min()), int(df['Average_Salary_USD'].max())),
        step=5000
    )

    st.markdown("---")
    st.markdown("**Built with ❤️ using Streamlit**")
    st.markdown("[GitHub](https://github.com) | [LinkedIn](https://linkedin.com)")

# ── APPLY FILTERS ───────────────────────────────────────────────────
fdf = df.copy()
if selected_industry != "All":
    fdf = fdf[fdf['Industry'] == selected_industry]
if selected_country != "All":
    fdf = fdf[fdf['Country'] == selected_country]
if risk_levels:
    fdf = fdf[fdf['Risk_Category'].isin(risk_levels)]
if education_levels:
    fdf = fdf[fdf['Education_Level'].isin(education_levels)]
fdf = fdf[(fdf['Average_Salary_USD'] >= salary_range[0]) & (fdf['Average_Salary_USD'] <= salary_range[1])]

# ── HEADER ──────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🤖 AI Impact on Jobs 2030</p>', unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color: #718096; font-size:1.1rem;'>"
    "Exploring how Artificial Intelligence reshapes the global workforce — "
    f"<b>{fdf.shape[0]:,}</b> of <b>{df.shape[0]:,}</b> records shown"
    "</p>",
    unsafe_allow_html=True
)
st.markdown("---")

# ── KPI METRICS ─────────────────────────────────────────────────────
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("👥 Total Employees", f"{fdf.shape[0]:,}")
c2.metric("🚨 Avg AI Risk", f"{fdf['AI_Replacement_Risk'].mean():.2f}")
c3.metric("💰 Avg Salary", f"${fdf['Average_Salary_USD'].mean():,.0f}")
c4.metric("📈 Avg Job Growth", f"{fdf['Job_Growth_2030'].mean():.1f}%")
c5.metric("😊 Avg Satisfaction", f"{fdf['Job_Satisfaction'].mean():.2f}/5")
high_risk_pct = (fdf['Risk_Category'] == 'High Risk').mean() * 100
c6.metric("⚠️ High Risk %", f"{high_risk_pct:.1f}%")

st.markdown("---")

# ── TABS ────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🚨 Risk Analysis",
    "💰 Salary Insights",
    "📈 Growth & Hiring",
    "🛠️ Skills",
    "🔥 Correlations",
    "😊 Satisfaction"
])

# ────────────────────────────────────────────────────────────────────
# TAB 1: RISK ANALYSIS
# ────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<p class="section-header">AI Replacement Risk Analysis</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        risk_ind = fdf.groupby('Industry')['AI_Replacement_Risk'].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(risk_ind, x='AI_Replacement_Risk', y='Industry', orientation='h',
                     color='AI_Replacement_Risk', color_continuous_scale='RdYlGn_r',
                     title='Avg AI Replacement Risk by Industry',
                     labels={'AI_Replacement_Risk': 'Risk Score', 'Industry': ''})
        fig.update_layout(coloraxis_showscale=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        risk_counts = fdf['Risk_Category'].value_counts().reset_index()
        risk_counts.columns = ['Category', 'Count']
        fig2 = px.pie(risk_counts, values='Count', names='Category',
                      color='Category',
                      color_discrete_map={
                          'Low Risk': '#2ecc71',
                          'Medium Risk': '#f39c12',
                          'High Risk': '#e74c3c'
                      },
                      title='Risk Category Distribution',
                      hole=0.4)
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

    # Risk by Job Title
    risk_job = fdf.groupby('Job_Title')['AI_Replacement_Risk'].mean().sort_values(ascending=False).head(12).reset_index()
    fig3 = px.bar(risk_job, x='Job_Title', y='AI_Replacement_Risk',
                  color='AI_Replacement_Risk', color_continuous_scale='Reds',
                  title='Top 12 High-Risk Job Titles',
                  labels={'AI_Replacement_Risk': 'Risk Score', 'Job_Title': ''})
    fig3.update_xaxes(tickangle=45)
    fig3.update_layout(coloraxis_showscale=False, height=400)
    st.plotly_chart(fig3, use_container_width=True)

    # Risk vs Future Demand
    fig4 = px.scatter(fdf, x='AI_Replacement_Risk', y='Future_Demand_Score',
                      color='Industry', size='Average_Salary_USD',
                      hover_data=['Job_Title', 'Country'],
                      title='AI Risk vs Future Demand Score (bubble = salary)',
                      opacity=0.7)
    fig4.update_layout(height=450)
    st.plotly_chart(fig4, use_container_width=True)

# ────────────────────────────────────────────────────────────────────
# TAB 2: SALARY INSIGHTS
# ────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-header">Salary Insights</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        sal_ind = fdf.groupby('Industry')['Average_Salary_USD'].median().sort_values(ascending=False).reset_index()
        fig = px.bar(sal_ind, x='Industry', y='Average_Salary_USD',
                     color='Average_Salary_USD', color_continuous_scale='Viridis',
                     title='Median Salary by Industry (USD)',
                     labels={'Average_Salary_USD': 'Salary (USD)'})
        fig.update_xaxes(tickangle=45)
        fig.update_layout(coloraxis_showscale=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        edu_order = ['High School', 'Bachelor', 'Master', 'PhD']
        sal_edu = fdf.groupby('Education_Level')['Average_Salary_USD'].median().reindex(edu_order).reset_index()
        fig2 = px.bar(sal_edu, x='Education_Level', y='Average_Salary_USD',
                      color='Education_Level',
                      color_discrete_sequence=px.colors.qualitative.Bold,
                      title='Median Salary by Education Level',
                      labels={'Average_Salary_USD': 'Salary (USD)', 'Education_Level': ''})
        fig2.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig2, use_container_width=True)

    # Salary distribution by company size
    fig3 = px.box(fdf, x='Company_Size', y='Average_Salary_USD',
                  color='Company_Size',
                  color_discrete_sequence=px.colors.qualitative.Set2,
                  title='Salary Distribution by Company Size',
                  labels={'Average_Salary_USD': 'Salary (USD)'})
    fig3.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig3, use_container_width=True)

    # Salary vs Experience
    fig4 = px.scatter(fdf, x='Years_Experience', y='Average_Salary_USD',
                      color='Education_Level', trendline='ols',
                      title='Salary vs Years of Experience',
                      hover_data=['Job_Title', 'Industry'],
                      opacity=0.6)
    fig4.update_layout(height=450)
    st.plotly_chart(fig4, use_container_width=True)

# ────────────────────────────────────────────────────────────────────
# TAB 3: GROWTH & HIRING
# ────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="section-header">Job Growth & Hiring Trends</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        growth_ind = fdf.groupby('Industry')['Job_Growth_2030'].mean().sort_values().reset_index()
        growth_ind['color'] = growth_ind['Job_Growth_2030'].apply(
            lambda x: '#e74c3c' if x < 0 else '#2ecc71')
        fig = px.bar(growth_ind, x='Job_Growth_2030', y='Industry', orientation='h',
                     color='Job_Growth_2030', color_continuous_scale='RdYlGn',
                     title='Avg Job Growth % by Industry (2030)',
                     labels={'Job_Growth_2030': 'Growth (%)'})
        fig.add_vline(x=0, line_dash='dash', line_color='white', line_width=1.5)
        fig.update_layout(coloraxis_showscale=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        trend_data = fdf.groupby(['Country', 'Hiring_Trend_2026']).size().reset_index(name='Count')
        fig2 = px.bar(trend_data, x='Country', y='Count', color='Hiring_Trend_2026',
                      barmode='stack',
                      color_discrete_map={
                          'Growing': '#2ecc71',
                          'Stable': '#f39c12',
                          'Declining': '#e74c3c'
                      },
                      title='Hiring Trend 2026 by Country',
                      labels={'Count': 'Employee Count'})
        fig2.update_xaxes(tickangle=45)
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

    # Growth by Automation Level
    growth_auto = fdf.groupby('Automation_Level')['Job_Growth_2030'].mean().reset_index()
    fig3 = px.bar(growth_auto, x='Automation_Level', y='Job_Growth_2030',
                  color='Job_Growth_2030', color_continuous_scale='RdYlGn',
                  title='Avg Job Growth by Automation Level',
                  labels={'Job_Growth_2030': 'Growth (%)'},
                  text='Job_Growth_2030')
    fig3.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig3.update_layout(coloraxis_showscale=False, height=350)
    st.plotly_chart(fig3, use_container_width=True)

# ────────────────────────────────────────────────────────────────────
# TAB 4: SKILLS
# ────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<p class="section-header">Required Skills Analysis</p>', unsafe_allow_html=True)

    all_skills = []
    for skills in fdf['Required_Skills']:
        all_skills.extend([s.strip() for s in str(skills).split(',')])
    skill_counts = Counter(all_skills)
    top_skills_df = pd.DataFrame(skill_counts.most_common(20), columns=['Skill', 'Count'])

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(top_skills_df.head(15), x='Count', y='Skill', orientation='h',
                     color='Count', color_continuous_scale='solar',
                     title='Top 15 Most Demanded Skills (2030)',
                     labels={'Count': 'Frequency'})
        fig.update_layout(coloraxis_showscale=False, height=500, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Skills by AI Tool Usage
        def top_n_skills(series, n=10):
            skills = []
            for row in series:
                skills.extend([s.strip() for s in str(row).split(',')])
            return pd.DataFrame(Counter(skills).most_common(n), columns=['Skill', 'Count'])

        high_s = top_n_skills(fdf[fdf['AI_Tool_Usage'] == 'High']['Required_Skills'])
        low_s  = top_n_skills(fdf[fdf['AI_Tool_Usage'] == 'Low']['Required_Skills'])

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name='High AI Usage', x=high_s['Skill'], y=high_s['Count'],
                              marker_color='#3498db', opacity=0.85))
        fig2.add_trace(go.Bar(name='Low AI Usage', x=low_s['Skill'], y=low_s['Count'],
                              marker_color='#e74c3c', opacity=0.85))
        fig2.update_layout(
            barmode='group',
            title='Top Skills: High vs Low AI Tool Usage',
            xaxis_tickangle=45,
            height=500
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Skills treemap
    top20 = pd.DataFrame(skill_counts.most_common(20), columns=['Skill', 'Count'])
    fig3 = px.treemap(top20, path=['Skill'], values='Count',
                      color='Count', color_continuous_scale='Blues',
                      title='Skills Treemap — Top 20')
    fig3.update_layout(height=400)
    st.plotly_chart(fig3, use_container_width=True)

# ────────────────────────────────────────────────────────────────────
# TAB 5: CORRELATIONS
# ────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown('<p class="section-header">Correlation Analysis</p>', unsafe_allow_html=True)

    num_cols = ['AI_Replacement_Risk', 'Future_Demand_Score', 'Average_Salary_USD',
                'Years_Experience', 'Job_Growth_2030', 'Work_Hours_Per_Week',
                'Performance_Score', 'Job_Satisfaction']

    corr = fdf[num_cols].corr()

    fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r',
                    zmin=-1, zmax=1,
                    title='Correlation Heatmap — Numerical Features',
                    aspect='auto')
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)

    # Pair scatter
    col1, col2 = st.columns(2)
    with col1:
        x_axis = st.selectbox("X Axis", num_cols, index=0)
    with col2:
        y_axis = st.selectbox("Y Axis", num_cols, index=1)

    fig2 = px.scatter(fdf, x=x_axis, y=y_axis, color='Industry',
                      opacity=0.6,
                      hover_data=['Job_Title', 'Country'],
                      title=f'{x_axis} vs {y_axis}')
    fig2.update_layout(height=450)
    st.plotly_chart(fig2, use_container_width=True)

# ────────────────────────────────────────────────────────────────────
# TAB 6: SATISFACTION
# ────────────────────────────────────────────────────────────────────
with tab6:
    st.markdown('<p class="section-header">Job Satisfaction & Upskilling</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        sat_ind = fdf.groupby('Industry')['Job_Satisfaction'].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(sat_ind, x='Job_Satisfaction', y='Industry', orientation='h',
                     color='Job_Satisfaction', color_continuous_scale='YlGn',
                     title='Avg Job Satisfaction by Industry (1-5)',
                     labels={'Job_Satisfaction': 'Satisfaction Score'})
        fig.update_layout(coloraxis_showscale=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        upskill = fdf.groupby(['Automation_Level', 'Upskilling_Needed']).size().reset_index(name='Count')
        fig2 = px.bar(upskill, x='Automation_Level', y='Count', color='Upskilling_Needed',
                      barmode='group',
                      color_discrete_map={'Yes': '#e74c3c', 'No': '#2ecc71'},
                      title='Upskilling Needed by Automation Level')
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

    # Satisfaction vs Performance
    fig3 = px.scatter(fdf, x='Performance_Score', y='Job_Satisfaction',
                      color='AI_Tool_Usage', size='Average_Salary_USD',
                      hover_data=['Job_Title', 'Industry'],
                      title='Performance Score vs Job Satisfaction (bubble = salary)',
                      opacity=0.7)
    fig3.update_layout(height=450)
    st.plotly_chart(fig3, use_container_width=True)

    # Remote Work by Country
    remote = fdf.groupby(['Country', 'Remote_Work_Possibility']).size().reset_index(name='Count')
    fig4 = px.bar(remote, x='Country', y='Count', color='Remote_Work_Possibility',
                  barmode='stack',
                  color_discrete_map={'Yes': '#2ecc71', 'No': '#e74c3c'},
                  title='Remote Work Possibility by Country')
    fig4.update_xaxes(tickangle=45)
    fig4.update_layout(height=400)
    st.plotly_chart(fig4, use_container_width=True)

# ── RAW DATA ────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 View Filtered Raw Data"):
    st.dataframe(fdf.drop(columns=['Risk_Category']), use_container_width=True)
    csv = fdf.to_csv(index=False)
    st.download_button("⬇️ Download Filtered CSV", data=csv,
                       file_name="ai_jobs_filtered.csv", mime="text/csv")
