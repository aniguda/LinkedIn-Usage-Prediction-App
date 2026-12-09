import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

st.title("LinkedIn User Prediction App")

# Data cleaning function for social media usage
def clean_sm(x):
    x = np.where(x == 1, 1, 0)
    return x

# Building and training the model
@st.cache_resource
def train_model():
    # Reading in the social media usage data
    s = pd.read_csv('social_media_usage.csv')

    # Cleaning the data and creating a new DataFrame with relevant features
    ss = pd.DataFrame({
        'sm_li': clean_sm(s['web1h']),
        'income': np.where(s['income'] > 9, np.nan, s['income']),
        'education': np.where(s['educ2'] > 8, np.nan, s['educ2']),
        'parent': np.where(s['par'] == 1, 1, np.where(s['par'] == 2, 0, np.nan)),
        'married': np.where(s['marital'] == 1, 1, np.where(s['marital'] <= 6, 0, np.nan)),
        'female': np.where(s['gender'] == 2, 1, np.where(s['gender'] <= 3, 0, np.nan)),
        'age': np.where(s['age'] > 98, np.nan, s['age'])
    })

    # Dropping rows with missing values
    ss = ss.dropna()

    # Creating the target vector and feature set for the regression model
    y = ss['sm_li']
    X = ss[['income', 'education', 'parent', 'married', 'female', 'age']]

    # Splitting the data into training and testing sets, with 80% of the data used for training and 20% for testing.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Creating a logistic regression model with balanced class weights
    lr = LogisticRegression(class_weight='balanced')
    lr.fit(X_train, y_train)

    return lr, ss

lr, ss = train_model()

# Building the user inputs for the model
income_options = {
    "Less than $10,000": 1,
    "$10,000 to $20,000": 2,
    "$20,000 to $30,000": 3,
    "$30,000 to $40,000": 4,
    "$40,000 to $50,000": 5,
    "$50,000 to $75,000": 6,
    "$75,000 to $100,000": 7,
    "$100,000 to $150,000": 8,
    "$150,000 or more": 9
}
income_label = st.selectbox("Household Income", list(income_options.keys()))
income = income_options[income_label]

education_options = {
    "Less than high school": 1,
    "High school incomplete": 2,
    "High school graduate": 3,
    "Some college, no degree": 4,
    "Two-year associate degree": 5,
    "Four-year college or university degree": 6,
    "Some postgraduate or professional schooling": 7,
    "Postgraduate or professional degree": 8
}
education_label = st.selectbox("Education Level", list(education_options.keys()))
education = education_options[education_label]

parent = st.selectbox("Is this person a parent?", ["Yes", "No"])
parent = 1 if parent == "Yes" else 0

married = st.selectbox("Is this person married?", ["Yes", "No"])
married = 1 if married == "Yes" else 0

female = st.selectbox("Is this person female?", ["Yes", "No"])
female = 1 if female == "Yes" else 0

age = st.slider("Age", 18, 97, 30)

# Dataframe from the user's inputs, with the same columns the model was trained on.
person = pd.DataFrame({
    'income': [income],
    'education': [education],
    'parent': [parent],
    'married': [married],
    'female': [female],
    'age': [age]
})

# Predicting the class and the probability of using LinkedIn
prediction = lr.predict(person)[0]
probability = lr.predict_proba(person)[0][1]

# Displaying the results to the user
st.subheader("Prediction Results")
if prediction == 1:
    st.success("This person is likely to use LinkedIn.")
else:
    st.error("This person is unlikely to use LinkedIn.")

# Displaying the probability as a percentage
st.metric("Probability of Using LinkedIn", f"{probability:.1%}")

# Comparing this profile's probability of using LinkedIn to the average adult in the data.
baseline = ss['sm_li'].mean()

comparison = pd.DataFrame({
    'Group': ['This Profile', 'Average Adult'],
    'Probability of Using LinkedIn': [probability, baseline]
})

st.subheader("Customer Type LinkedIn Usage vs Average Adult")
st.bar_chart(comparison, x='Group', y='Probability of Using LinkedIn')

# Showing how this profile's probability changes with age compared to the average adult.
ages = pd.DataFrame({
    'income': income,
    'education': education,
    'parent': parent,
    'married': married,
    'female': female,
    'age': range(18, 98)
})
ages['This Profile'] = lr.predict_proba(ages[['income', 'education', 'parent', 'married', 'female', 'age']])[:, 1]
ages['Average Adult'] = ss['sm_li'].mean()

st.subheader("LinkedIn Probability by Age vs Average Adult")
st.line_chart(ages, x='age', y=['This Profile', 'Average Adult'])