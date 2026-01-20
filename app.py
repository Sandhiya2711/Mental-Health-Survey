import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import nltk
from nltk.corpus import stopwords
st.set_page_config(
    page_title="Mental Health Survey Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
    <style>
        body { background-color: #0d0d0d; }
        .stApp { background-color: #0d0d0d; color: white; }
        .sidebar .sidebar-content { background-color: #1a1a1a !important; }
        h2, h3, h4 { color: #00eaff; }
    </style>
""", unsafe_allow_html=True)
df = pd.read_csv("C:\\Users\\Ganesh\\Downloads\\dev  pro\\cleaned_dataset.csv")
st.title("🧠 Mental Health Survey Dashboard")
st.write("Explore the dataset using **ALL VISUALIZATIONS** with full filter support.")
numeric_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
category_cols = df.select_dtypes(include=['object']).columns.tolist()
st.sidebar.header("🔍 Global Filters")
filtered_df = df.copy()
for col in category_cols:
    vals = filtered_df[col].dropna().unique()
    sel = st.sidebar.multiselect(f"{col}", vals, default=vals)
    filtered_df = filtered_df[filtered_df[col].isin(sel)]
for col in numeric_cols:
    mn, mx = float(filtered_df[col].min()), float(filtered_df[col].max())
    r = st.sidebar.slider(f"{col}", mn, mx, (mn, mx))
    filtered_df = filtered_df[(filtered_df[col] >= r[0]) & (filtered_df[col] <= r[1])]
st.header("📌 UNIVARIATE ANALYSIS")
c1, c2 = st.columns(2)
with c1:
    st.subheader("Histogram")
    num_col = st.selectbox("Select numerical column", numeric_cols)
    fig1 = px.histogram(filtered_df, x=num_col, nbins=25, color_discrete_sequence=["cyan"])
    fig1.update_layout(template="plotly_dark")
    st.plotly_chart(fig1, use_container_width=True)
with c2:
    st.subheader("Count Plot")
    cat_col = st.selectbox("Select categorical column", category_cols)
    cat_df = filtered_df[cat_col].value_counts().reset_index()
    cat_df.columns = [cat_col, "count"]
    fig2 = px.bar(cat_df, x=cat_col, y="count", color="count")
    fig2.update_layout(template="plotly_dark")
    st.plotly_chart(fig2, use_container_width=True)
st.header("📌 BIVARIATE ANALYSIS")
c3, c4 = st.columns(2)
with c3:
    st.subheader("Scatter Plot")
    x = st.selectbox("X-Axis", numeric_cols, key="scx")
    y = st.selectbox("Y-Axis", numeric_cols, key="scy")
    fig3 = px.scatter(filtered_df, x=x, y=y, color=y)
    fig3.update_layout(template="plotly_dark")
    st.plotly_chart(fig3, use_container_width=True)
with c4:
    st.subheader("Box Plot")
    sel_cat = st.selectbox("Category", category_cols, key="boxCat")
    sel_num = st.selectbox("Numeric", numeric_cols, key="boxNum")
    fig4 = px.box(filtered_df, x=sel_cat, y=sel_num, color=sel_cat)
    fig4.update_layout(template="plotly_dark")
    st.plotly_chart(fig4, use_container_width=True)
st.header("📌 MULTIVARIATE ANALYSIS")
st.subheader("🔥 Correlation Heatmap")
method = st.selectbox("Correlation Method", ["pearson","spearman","kendall"])
select_cols = st.multiselect("Select numeric columns", numeric_cols, default=numeric_cols[:8])
if len(select_cols) >= 2:
    corr = filtered_df[select_cols].corr(method=method)
    fig_hm, ax = plt.subplots(figsize=(12,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    st.pyplot(fig_hm)
st.subheader("🌐 3D Scatter Plot")
if len(numeric_cols) >= 3:
    x3 = st.selectbox("3D-X", numeric_cols)
    y3 = st.selectbox("3D-Y", numeric_cols)
    z3 = st.selectbox("3D-Z", numeric_cols)
    fig6 = px.scatter_3d(filtered_df, x=x3, y=y3, z=z3)
    fig6.update_layout(template="plotly_dark")
    st.plotly_chart(fig6, use_container_width=True)
st.header("⚡ ADVANCED VISUALIZATIONS")
st.subheader("🎻 Violin Plot")
vcat = st.selectbox("Violin Category", category_cols)
vnum = st.selectbox("Violin Numeric", numeric_cols)
fig_violin = px.violin(filtered_df, x=vcat, y=vnum, box=True)
fig_violin.update_layout(template="plotly_dark")
st.plotly_chart(fig_violin, use_container_width=True)
st.subheader("🎯 Strip Plot")
fig_strip = px.strip(filtered_df, x=vcat, y=vnum, color=vcat)
fig_strip.update_layout(template="plotly_dark")
st.plotly_chart(fig_strip, use_container_width=True)
st.subheader("🌳 Treemap")
if len(category_cols) >= 2:
    parent_cat = st.selectbox("Parent Category", category_cols, key="tree_parent")
    child_options = [c for c in category_cols if c != parent_cat]
    if not child_options:
        st.warning("⚠ No valid child categories available.")
    else:
        child_cat = st.selectbox("Child Category", child_options, key="tree_child")

        try:
            tdf = filtered_df.groupby([parent_cat, child_cat]).size().reset_index(name="count")
            tree = px.treemap(tdf, path=[parent_cat, child_cat], values="count",
                              color="count", color_continuous_scale="teal")
            tree.update_layout(template="plotly_dark")
            st.plotly_chart(tree, use_container_width=True)
        except Exception as e:
            st.error(f"Treemap error: {e}")
st.subheader("🌗 Sunburst Chart")
if len(category_cols) >= 2:
    try:
        sun_df = filtered_df.groupby([parent_cat, child_cat]).size().reset_index(name="count")
        sun = px.sunburst(sun_df, path=[parent_cat, child_cat], values="count",
                          color="count", color_continuous_scale="viridis")
        sun.update_layout(template="plotly_dark")
        st.plotly_chart(sun, use_container_width=True)
    except Exception as e:
        st.error(f"Sunburst error: {e}")
st.subheader("📈 KDE Histogram")
knum = st.selectbox("Select numeric column", numeric_cols, key="kde")
fig_kde, ax = plt.subplots(figsize=(8,4))
sns.histplot(filtered_df[knum], kde=True, color="cyan")
st.pyplot(fig_kde)
st.subheader("🫧 Bubble Chart")
if len(numeric_cols) >= 3:
    bx = st.selectbox("Bubble X", numeric_cols)
    by = st.selectbox("Bubble Y", numeric_cols)
    bs = st.selectbox("Bubble Size", numeric_cols)
    bub = px.scatter(filtered_df, x=bx, y=by, size=bs, color=by)
    bub.update_layout(template="plotly_dark")
    st.plotly_chart(bub, use_container_width=True)
st.header("📊 Bar Charts with Filters")
main_cat = st.selectbox("Main Category (X-axis)", category_cols, key="bar_main")
sub_cat = st.selectbox("Sub Category (Color Group)", category_cols, key="bar_sub")

if main_cat == sub_cat:
    st.warning("⚠ Choose two different categories.")
else:
    bar_df = filtered_df.groupby([main_cat, sub_cat]).size().reset_index(name="count")

    st.subheader("🍭 Grouped Bar Chart")
    gbar = px.bar(bar_df, x=main_cat, y="count", color=sub_cat,
                  barmode="group", text_auto=True)
    gbar.update_layout(template="plotly_dark")
    st.plotly_chart(gbar, use_container_width=True)

    st.subheader("🍫 Stacked Bar Chart")
    sbar = px.bar(bar_df, x=main_cat, y="count", color=sub_cat,
                  barmode="relative", text_auto=True)
    sbar.update_layout(template="plotly_dark")
    st.plotly_chart(sbar, use_container_width=True)
st.header("📝 Word Frequency Chart")
text_cols = [c for c in category_cols if filtered_df[c].astype(str).str.len().mean() > 10]
if text_cols:
    txt_col = st.selectbox("Select text column", text_cols)
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))
    search_word = st.text_input("🔍 Filter words containing (optional):", "")
    remove_sw = st.checkbox("Remove common stopwords", value=True)
    words = " ".join(filtered_df[txt_col].dropna()).lower().split()
    if remove_sw:
        words = [w for w in words if w not in stop_words]
    if search_word.strip():
        words = [w for w in words if search_word.lower() in w]
    freq_df = pd.DataFrame(Counter(words).most_common(25), columns=["word","count"])
    wf = px.bar(freq_df, x="word", y="count", color="count", text_auto=True)
    wf.update_layout(template="plotly_dark")
    st.plotly_chart(wf, use_container_width=True)
st.success("Dashboard Loaded with ALL Graphs 🚀")