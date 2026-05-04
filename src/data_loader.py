import pandas as pd

file = 'UCI_Credit_Card.csv'

def load_data(file):
    df = pd.read_csv(file)
    return df