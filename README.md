# TRM Predictor - Machine Learning Project

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31.0-FF4B4B.svg?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4.0-F7931E.svg?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-2.2.0-150458.svg?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Este proyecto implementa el ciclo de vida completo de Machine Learning utilizando la metodología **CRISP-ML** para predecir la Tasa Representativa del Mercado (TRM) en Colombia.

## Estructura del Proyecto

Se ha dividido el análisis en tres cuadernos para facilitar el seguimiento detallado de cada fase:

- `TRM.csv`: Dataset original con los registros históricos de la TRM.
- `TRM_clean.csv`: Dataset procesado y limpio generado por el pipeline de ETL.
- `01_ETL_TRM.ipynb`: Cuaderno Jupyter enfocado a detalle en la Extracción, Transformación y Carga de datos, comentando línea por línea.
- `02_EDA_TRM.ipynb`: Cuaderno Jupyter enfocado en el Análisis Exploratorio, con visualizaciones, distribuciones y estadísticas.
- `03_Model_TRM.ipynb`: Cuaderno Jupyter detallando paso a paso (Paso 1, Paso 2...) la ingeniería de características, entrenamiento y evaluación del modelo de Regresión Lineal.
- `index.html`: Landing page diseñada para ser desplegada en GitHub Pages. Explica el problema, los objetivos y describe las variables del dataset.
- `app.py`: Aplicación web interactiva desarrollada con **Streamlit**. Permite visualizar los datos históricos y hacer predicciones interactivas utilizando el modelo entrenado.
- `requirements.txt`: Lista de dependencias de Python necesarias para ejecutar el proyecto.

## Requisitos Previos

> [!IMPORTANT]
> **Versión Funcional de Python:** Este proyecto y la aplicación de Streamlit requieren **Python 3.9 o superior**. Asegúrate de tener una versión compatible antes de comenzar.

## Instrucciones de Instalación Local

1. Clona este repositorio o descarga los archivos en una carpeta local.
2. (Recomendado) Crea un entorno virtual:
   ```bash
   python -m venv venv
   # En Windows:
   venv\Scripts\activate
   # En Linux/Mac:
   source venv/bin/activate
   ```
3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## Ejecución de Cuadernos Jupyter

Para explorar el análisis paso a paso, ejecuta los cuadernos en orden:
```bash
jupyter notebook
```
Abre los archivos `01_ETL_TRM.ipynb`, `02_EDA_TRM.ipynb` y `03_Model_TRM.ipynb`.

## Ejecución de la App (Streamlit)

Para lanzar el dashboard interactivo:
```bash
streamlit run app.py
```
Esto abrirá una pestaña en tu navegador web por defecto (usualmente en `http://localhost:8501`).

## Despliegue

- **Landing Page:** Puede ser subida a un repositorio de GitHub y habilitar la funcionalidad de **GitHub Pages** seleccionando la rama `main` y la carpeta raíz (`/`).
- **Aplicación Web:** Sube este código a un repositorio de GitHub (incluyendo los archivos CSV y `requirements.txt`) y conéctalo a **Streamlit Community Cloud** para desplegar la app.
