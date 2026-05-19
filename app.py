import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# load model + data
model = pickle.load(open("student_model.pkl","rb"))
df = pd.read_csv("Student_Performance.csv")

st.set_page_config(
    page_title="Student Performance Dashboard",
    layout="wide"
)

st.title("📊 Student Performance Prediction Dashboard")

tab1,tab2 = st.tabs(["Prediction","Analytics"])

# ---------------- Prediction ----------------

with tab1:

    st.subheader("Predict Student Performance")

    col1,col2=st.columns(2)

    with col1:
        hours=st.slider("Hours Studied",1,10,5)
        scores=st.slider("Previous Scores",0,100,70)
        sleep=st.slider("Sleep Hours",1,10,7)

    with col2:
        papers=st.slider(
            "Sample Papers Practiced",
            0,10,3
        )

        activity=st.selectbox(
            "Extracurricular Activities",
            ["No","Yes"]
        )

    activity_val=1 if activity=="Yes" else 0

    if st.button("Predict"):

        data=pd.DataFrame({
            'Hours Studied':[hours],
            'Previous Scores':[scores],
            'Sleep Hours':[sleep],
            'Sample Question Papers Practiced':[papers],
            'Extracurricular Activities_Yes':[activity_val]
        })

        pred=model.predict(data)

        st.success(
            f"Predicted Performance: {pred[0]:.2f}"
        )

# ---------------- Analytics ----------------

with tab2:

    st.subheader("Dataset Insights")

    c1,c2=st.columns(2)

    with c1:

        fig,ax=plt.subplots(figsize=(8,5))

        sns.heatmap(
            df.select_dtypes(
                include=['int64','float64']
            ).corr(),
            annot=True,
            ax=ax
        )

        ax.set_title("Correlation Heatmap")

        st.pyplot(fig)

    with c2:

        fig,ax=plt.subplots()

        sns.histplot(
            df["Performance Index"],
            kde=True,
            ax=ax
        )

        ax.set_title(
            "Performance Distribution"
        )

        st.pyplot(fig)

    c3,c4=st.columns(2)

    with c3:

        fig,ax=plt.subplots()

        sns.scatterplot(
            x="Hours Studied",
            y="Performance Index",
            data=df,
            ax=ax
        )

        ax.set_title(
            "Hours Studied vs Performance"
        )

        st.pyplot(fig)

    with c4:

        fig,ax=plt.subplots()

        sns.boxplot(
            x="Extracurricular Activities",
            y="Performance Index",
            data=df,
            ax=ax
        )

        ax.set_title(
            "Activities vs Performance"
        )

        st.pyplot(fig)

st.sidebar.header("Project Info")

st.sidebar.write("""
Model: Multiple Linear Regression

Dataset Size: 10,000 rows

R² Score: 0.989

MAE: 1.61
""")