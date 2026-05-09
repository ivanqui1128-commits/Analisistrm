import pandas as pd
df_raw = pd.read_csv('TRM.csv')
df_raw['VIGENCIADESDE'] = pd.to_datetime(df_raw['VIGENCIADESDE'], format='%d/%m/%Y', errors='coerce')
df_raw['VIGENCIAHASTA'] = pd.to_datetime(df_raw['VIGENCIAHASTA'], format='%d/%m/%Y', errors='coerce')
df_clean = df_raw.dropna(subset=['VIGENCIADESDE', 'VALOR']).copy()
df_clean.sort_values('VIGENCIADESDE', inplace=True)
df_clean = df_clean.rename(columns={'VIGENCIADESDE': 'Fecha', 'VALOR': 'TRM'})
df_clean = df_clean[['Fecha', 'TRM']]
df_clean.set_index('Fecha', inplace=True)
df_clean = df_clean.resample('D').ffill()
df_clean.to_csv('TRM_clean.csv')
print("TRM_clean.csv generated successfully.")
