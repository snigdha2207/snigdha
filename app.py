
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.cluster import KMeans
import plotly.express as px
from mlxtend.frequent_patterns import apriori, association_rules

st.title("Petite Fashion Intelligence Dashboard")

# Upload dataset
uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Data Preview", df.head())

    # Encoding
    df_encoded = df.copy()
    le = LabelEncoder()
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object':
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

    # Split features & target
    target = 'purchase_intent'
    if target in df_encoded.columns:
        X = df_encoded.drop(columns=[target])
        y = df_encoded[target]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        # Classification
        clf = RandomForestClassifier()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        st.subheader("Classification Metrics")
        st.write("Accuracy:", accuracy_score(y_test, y_pred))
        st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
        st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
        st.write("F1 Score:", f1_score(y_test, y_pred, average='weighted'))

        # ROC
        try:
            y_prob = clf.predict_proba(X_test)[:,1]
            fpr, tpr, _ = roc_curve(y_test, y_prob, pos_label=y_test.max())
            roc_auc = auc(fpr, tpr)
            fig = px.line(x=fpr, y=tpr, title=f"ROC Curve (AUC={roc_auc:.2f})")
            st.plotly_chart(fig)
        except:
            st.write("ROC not available for multi-class")

        # Feature Importance
        importance = clf.feature_importances_
        fig2 = px.bar(x=X.columns, y=importance, title="Feature Importance")
        st.plotly_chart(fig2)

        # Regression
        reg = RandomForestRegressor()
        reg.fit(X_train, y_train)
        st.subheader("Regression Model Ready")

        # Clustering
        kmeans = KMeans(n_clusters=3)
        clusters = kmeans.fit_predict(X)
        df['Cluster'] = clusters
        st.subheader("Clustering Output")
        st.write(df[['Cluster']].value_counts())

        # Association Rules
        st.subheader("Association Rules")
        try:
            basket = df_encoded.applymap(lambda x: 1 if x > 0 else 0)
            freq = apriori(basket, min_support=0.1, use_colnames=True)
            rules = association_rules(freq, metric="lift", min_threshold=1.0)
            st.write(rules[['antecedents','consequents','support','confidence','lift']].head())
        except:
            st.write("Association rules not generated")
