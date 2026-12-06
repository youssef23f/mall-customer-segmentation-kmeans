import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from plotter import plotlip
import joblib

class KMeansModel:
    def loading_data(self):
        df_raw = pd.read_csv('Mall_Customers.csv')
        self.df = df_raw.copy()
        self.X = self.df[['Annual Income (k$)', 'Spending Score (1-100)', 'Age']]

    def scaler(self):
        self.Scaler= StandardScaler()
        self.X_scaler = self.Scaler.fit_transform(self.X)

    def fit_model(self):
        self.Model = KMeans(n_clusters=6, random_state=42, n_init=10)
        self.Predict = self.Model.fit_predict(self.X_scaler)
        print(self.Predict)

    def back_center(self):
        SC = self.Model.cluster_centers_
        self.SMC = self.Scaler.inverse_transform(SC)
        self.SMC = pd.DataFrame(self.SMC, columns=['Annual Income (k$)', 'Spending Score (1-100)', 'Age'])
        print(f"inverse Scaler {self.SMC}")

    def save_model(self):
        joblib.dump(self.Scaler, 'scaler.joblib')
        joblib.dump(self.Model, 'model.joblib')

def main():
    Model_KMeans = KMeansModel()
    plotter_obj = plotlip()
    plotter_obj.Sca()
    plotter_obj.plot()
    Model_KMeans.loading_data()
    Model_KMeans.scaler()
    Model_KMeans.fit_model()
    Model_KMeans.back_center()
    Model_KMeans.save_model()

if __name__ == '__main__':
    main()
