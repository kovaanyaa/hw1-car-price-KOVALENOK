import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

#  загрузка модели и артефактов
@st.cache_resource
def load_artifacts():
    artifacts = joblib.load('car_price_model.pkl')
    return artifacts

artifacts = load_artifacts()
model = artifacts['model']
scaler = artifacts['scaler']
feature_names = artifacts['features']

# настройка страницы 
st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("предсказание стоимости автомобиля")
st.markdown("введите характеристики автомобиля, чтобы узнать его примерную стоимость.")

# боковая панель для ввода признаков
st.sidebar.header("параметры автомобиля")

def user_input_features():
    year = st.sidebar.slider("год выпуска", 1990, 2024, 2015)
    km_driven = st.sidebar.number_input("пробег (км)", min_value=0, max_value=500000, value=50000)
    mileage = st.sidebar.number_input("расход (kmpl)", min_value=0.0, max_value=50.0, value=18.0)
    engine = st.sidebar.number_input("объем двигателя (CC)", min_value=500, max_value=5000, value=1200)
    max_power = st.sidebar.number_input("мощность (bhp)", min_value=20.0, max_value=500.0, value=80.0)
    seats = st.sidebar.selectbox("количество мест", [2, 4, 5, 6, 7, 8, 9, 10])
    
    # категориальные признаки 
    fuel = st.sidebar.selectbox("Тип топлива", ['Diesel', 'Petrol', 'CNG', 'LPG', 'Electric'])
    seller_type = st.sidebar.selectbox("Тип продавца", ['Individual', 'Dealer', 'Trustmark Dealer'])
    transmission = st.sidebar.selectbox("Коробка передач", ['Manual', 'Automatic'])
    owner = st.sidebar.selectbox("Владелец", ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'])

    data = {
        'year': year,
        'km_driven': km_driven,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# предсказание
st.subheader("результат предсказания")
if st.button("рассчитать стоимость"):
    input_encoded = pd.get_dummies(input_df, columns=['fuel', 'seller_type', 'transmission', 'owner', 'seats'])
    
    input_encoded = input_encoded.reindex(columns=feature_names, fill_value=0)
    
    input_scaled = scaler.transform(input_encoded)
    
    prediction = model.predict(input_scaled)[0]
    
    st.success(f"примерная стоимость автомобиля: **{prediction:,.0f}**")

# визуализация коэффициентов модели
st.subheader("важность признаков (коэффициенты модели)")
if st.checkbox("показать важность признаков"):
    # получаем коэффициенты из модели
    coefs = pd.Series(model.coef_, index=feature_names)
    top_coefs = coefs.abs().nlargest(10).index
    coefs_to_plot = coefs[top_coefs].sort_values()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['red' if c < 0 else 'green' for c in coefs_to_plot]
    coefs_to_plot.plot(kind='barh', ax=ax, color=colors)
    ax.set_title("топ-10 признаков по влиянию на цену")
    ax.set_xlabel("значение коэффициента")
    st.pyplot(fig)
