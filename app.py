
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("Student Performance Prediction")
st.write("Predict student marks using Machine Learning")

data = {
    "Study_Hours": [2, 5, 3, 8, 6, 1, 7, 4],
    "Attendance": [60, 90, 70, 95, 85, 50, 92, 75],
    "Previous_Marks": [40, 75, 55, 90, 80, 30, 85, 65],
    "Final_Marks": [45, 80, 60, 95, 85, 35, 90, 70]
}

df = pd.DataFrame(data)

X = df[["Study_Hours", "Attendance", "Previous_Marks"]]
y = df["Final_Marks"]

model = LinearRegression()
model.fit(X, y)

name = st.text_input("Student Name")
hours = st.number_input("Study Hours", 0, 12, 5)
attendance = st.number_input("Attendance (%)", 0, 100, 80)
previous = st.number_input("Previous Marks", 0, 100, 70)

if st.button("Predict Marks"):
    student = pd.DataFrame({
        "Study_Hours": [hours],
        "Attendance": [attendance],
        "Previous_Marks": [previous]
    })

    result = model.predict(student)[0]

    st.success(f"Hello {name}! Predicted Marks: {result:.2f}")
