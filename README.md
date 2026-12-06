<div align="center">

# 🛍️ Mall Customer Segmentation — End-to-End K-Means Pipeline

**An object-oriented Machine Learning pipeline and interactive Streamlit web application that segments retail customers into 6 distinct behavioral groups.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-K--Means-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://mall-customer-segmentation-kmeans-qobstmkgkshrambp4ebfgr.streamlit.app/)

[🚀 Live Demo](https://mall-customer-segmentation-kmeans-qobstmkgkshrambp4ebfgr.streamlit.app/) • [📊 Methodology](#-model-evaluation--visualizations) • [⚙️ Local Setup](#-installation--local-setup)

</div>

---

## 📌 Project Overview
Understanding customer purchasing behavior is essential for targeted marketing and retention strategies. This project implements a modular **Unsupervised Machine Learning** workflow using **K-Means Clustering (`K = 6`)** to categorize mall shoppers based on demographic and spending metrics, deployed as a responsive web application.

### 🎯 Input Features
| Feature | Scale / Unit | Role in Segmentation |
| :--- | :--- | :--- |
| **Annual Income (k$)** | Continuous (`k$`) | Measures customer purchasing capacity |
| **Spending Score (1-100)** | `1` – `100` | Captures behavioral engagement & spending propensity |
| **Age** | Years | Adds demographic context to spending patterns |

---

## 🏗️ System Architecture & Workflow

```mermaid
flowchart LR
    A["Mall_Customers.csv"] --> B["KMeansModel Class"]
    B --> C["StandardScaler"]
    C --> D["KMeans Fit (K=6)"]
    D --> E["Inverse Centroids (SMC)"]
    D --> F["joblib Persistence"]
    F --> G["Streamlit app.py"]
    G --> H["Real-Time Cluster Prediction"]
```
Data Preprocessing (StandardScaler): Normalizes feature scales ($\mu = 0, \sigma = 1$) so high-magnitude features do not dominate Euclidean distance calculations.Optimal $K$ Selection (plotter.py): Evaluates $K \in [2, 10]$ using Inertia (Elbow Method) and Silhouette Score.Model Training & Centroid Recovery: Trains KMeans(n_clusters=6, n_init=10, random_state=42) and applies inverse_transform to inspect real-world cluster centroids (SMC).Deployment (app.py): Loads serialized model.joblib and scaler.joblib with @st.cache_resource for fast, interactive predictions.

📊 Model Evaluation & Visualizations1. Elbow Method (Inertia) & Silhouette AnalysisTo validate the optimal number of clusters, both within-cluster sum of squares (Inertia) and cluster separation (Silhouette Score) were evaluated across $K = 2 \dots 10$:Elbow Method (Inertia)Silhouette Score by K2. Streamlit Web Application Preview

📂 Repository Structure
mall-customer-segmentation-kmeans/
├── assets/
│   ├── elbow_method.png        # Inertia curve across K=2..10
│   ├── silhouette_score.png    # Silhouette evaluation plot
│   └── app_preview.png         # Screenshot of the Streamlit UI
├── app.py                      # Streamlit web application
├── main.py                     # KMeansModel OOP training & export pipeline
├── plotter.py                  # Elbow & Silhouette visualization module
├── model.joblib                # Serialized K-Means model (K=6)
├── scaler.joblib               # Serialized StandardScaler
├── Mall_Customers.csv          # Dataset
└── requirements.txt            # Python dependencies

⚙️ Installation & Local Setup
Clone the repository:
git clone [https://github.com/](https://github.com/)youssef23f/mall-customer-segmentation-kmeansgit
cd mall-customer-segmentation-kmeans

Install dependencies:

pip install -r requirements.txt
Run the training pipeline (optional — artifacts are already included):

python main.py
Launch the Streamlit app:

streamlit run app.py

🛠️ Tech Stack
Language: Python

Data & ML: Pandas, Scikit-Learn (KMeans, StandardScaler, silhouette_score), Joblib

Visualization: Matplotlib

Frontend & Deployment: Streamlit, Streamlit Community Cloud