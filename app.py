import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Configuración de la página
st.set_page_config(
    page_title="Predicción de TRM",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo para Seaborn
sns.set_theme(style="darkgrid")

st.title("📈 Dashboard Predictivo: TRM (USD/COP)")
st.markdown("""
Esta aplicación permite visualizar el comportamiento histórico de la Tasa Representativa del Mercado en Colombia y predecir su próximo valor mediante un modelo de **Regresión Lineal**, aplicando la metodología **CRISP-ML**.
""")

# ---- 1. Carga y ETL de Datos (Cached para rendimiento) ----
@st.cache_data
def load_and_preprocess_data():
    clean_path = 'TRM_clean.csv'
    raw_path = 'TRM.csv'
    import os
    
    # Si el CSV limpio ya existe, simplemente lo cargamos
    if os.path.exists(clean_path):
        df = pd.read_csv(clean_path, parse_dates=['Fecha'])
        df.set_index('Fecha', inplace=True)
        return df

    # Si no existe, aplicamos el ETL y generamos el CSV limpio
    try:
        df_raw = pd.read_csv(raw_path)
    except FileNotFoundError:
        st.error("No se encontró el archivo 'TRM.csv' en el directorio actual. Asegúrese de que esté en la misma carpeta que 'app.py'.")
        return None
    
    # ETL
    df_raw['VIGENCIADESDE'] = pd.to_datetime(df_raw['VIGENCIADESDE'], format='%d/%m/%Y', errors='coerce')
    df_raw.dropna(subset=['VIGENCIADESDE', 'VALOR'], inplace=True)
    df_raw.sort_values('VIGENCIADESDE', inplace=True)
    df_clean = df_raw.rename(columns={'VIGENCIADESDE': 'Fecha', 'VALOR': 'TRM'})
    df_clean = df_clean[['Fecha', 'TRM']]
    df_clean.set_index('Fecha', inplace=True)
    df_clean = df_clean.resample('D').ffill() # Completar días faltantes
    
    # Guardar el CSV limpio
    df_clean.to_csv(clean_path)
    
    return df_clean

df = load_and_preprocess_data()

if df is not None:
    # ---- 2. Ingeniería de Variables y Modelado ----
    df_model = df.copy()
    df_model['Lag_1'] = df_model['TRM'].shift(1)
    df_model['Rolling_Mean_7'] = df_model['TRM'].shift(1).rolling(window=7).mean()
    df_model.dropna(inplace=True)

    X = df_model[['Lag_1', 'Rolling_Mean_7']]
    y = df_model['TRM']

    # Entrenar modelo (es muy rápido, se puede hacer en memoria)
    model = LinearRegression()
    model.fit(X, y)

    # ---- 3. Barra Lateral (Sidebar) ----
    st.sidebar.header("Panel de Control")
    st.sidebar.write("**Información del Modelo**")
    st.sidebar.write("Algoritmo: Regresión Lineal")
    
    # Calcular R2 general
    y_pred_all = model.predict(X)
    st.sidebar.metric("R² Score (Ajuste)", f"{r2_score(y, y_pred_all):.4f}")
    st.sidebar.metric("RMSE global", f"{np.sqrt(mean_squared_error(y, y_pred_all)):.2f}")

    st.sidebar.markdown("---")
    st.sidebar.write("**Predicción Interactiva**")
    
    # Tomar el último dato disponible
    last_date = df.index[-1]
    last_trm = df['TRM'].iloc[-1]
    last_rolling = df['TRM'].tail(7).mean()

    st.sidebar.write(f"Última TRM conocida ({last_date.strftime('%Y-%m-%d')}): **${last_trm:,.2f}**")
    
    # Predicción para el "siguiente día"
    next_features = pd.DataFrame({'Lag_1': [last_trm], 'Rolling_Mean_7': [last_rolling]})
    next_pred = model.predict(next_features)[0]

    if st.sidebar.button("Predecir Siguiente Día"):
        st.sidebar.success(f"Predicción TRM: **${next_pred:,.2f}**")
        st.sidebar.caption("Basado en el Lag(1) y Promedio Móvil(7)")

    # ---- 4. Visualización (EDA) ----
    tab1, tab2, tab3 = st.tabs(["Histórico de la TRM", "Distribución de Datos", "Real vs Predicción"])

    with tab1:
        st.subheader("Evolución de la Tasa de Cambio (USD/COP)")
        
        # Filtro de años para mejor visualización
        years = df.index.year.unique().tolist()
        selected_years = st.slider("Seleccione rango de años", min_value=min(years), max_value=max(years), value=(max(years)-5, max(years)))
        
        mask = (df.index.year >= selected_years[0]) & (df.index.year <= selected_years[1])
        df_filtered = df.loc[mask]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(df_filtered.index, df_filtered['TRM'], color='#1f77b4', linewidth=1.5)
        ax.set_ylabel("TRM (COP)")
        ax.set_xlabel("Fecha")
        st.pyplot(fig)

    with tab2:
        st.subheader("Distribución de Frecuencias de la TRM")
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        sns.histplot(df['TRM'], bins=60, kde=True, color='#9467bd', ax=ax2)
        ax2.set_xlabel("Valor TRM (COP)")
        ax2.set_ylabel("Frecuencia (Días)")
        st.pyplot(fig2)

    with tab3:
        st.subheader("Ajuste del Modelo (Últimos 100 días)")
        st.write("Comparación entre los valores reales de la TRM y las predicciones que generó el modelo (Training Set).")
        
        # Mostrar solo los últimos 100 datos para que la gráfica sea legible
        plot_df = df_model.tail(100).copy()
        plot_pred = model.predict(plot_df[['Lag_1', 'Rolling_Mean_7']])
        
        fig3, ax3 = plt.subplots(figsize=(12, 5))
        ax3.plot(plot_df.index, plot_df['TRM'], label='TRM Real', color='blue', marker='o', markersize=3)
        ax3.plot(plot_df.index, plot_pred, label='Predicción', color='orange', linestyle='--')
        ax3.legend()
        ax3.set_ylabel("TRM (COP)")
        st.pyplot(fig3)

else:
    st.warning("No hay datos disponibles para mostrar el dashboard.")
