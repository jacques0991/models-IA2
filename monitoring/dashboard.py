import streamlit as st
import pandas as pd
import sqlite3
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
import numpy as np

st.set_page_config(
    page_title="Fashion Classifier Monitoring",
    page_icon="👗",
    layout="wide"
)

# Titre
st.title("📊 Dashboard de Supervision - Fashion Classifier")
st.markdown("---")

# Connexion à la base de données
@st.cache_resource
def get_connection():
    return sqlite3.connect("monitoring/metrics.db")

conn = get_connection()

# Sidebar - Filtres
st.sidebar.header("Filtres")
hours_back = st.sidebar.slider("Heures à afficher", 1, 168, 24)

# Calcul de la date de début
start_date = datetime.datetime.now() - datetime.timedelta(hours=hours_back)

# 1. Métriques système
st.header("📈 Métriques Système")

# Récupérer les données
system_query = f"""
SELECT timestamp, cpu_percent, memory_percent, disk_percent
FROM system_metrics 
WHERE timestamp > '{start_date.isoformat()}'
ORDER BY timestamp
"""

system_df = pd.read_sql(system_query, conn)

if not system_df.empty:
    fig_system = make_subplots(
        rows=3, cols=1,
        subplot_titles=("CPU %", "Mémoire %", "Disque %"),
        vertical_spacing=0.1
    )
    
    # CPU
    fig_system.add_trace(
        go.Scatter(x=system_df['timestamp'], y=system_df['cpu_percent'],
                  mode='lines', name='CPU', line=dict(color='blue')),
        row=1, col=1
    )
    
    # Mémoire
    fig_system.add_trace(
        go.Scatter(x=system_df['timestamp'], y=system_df['memory_percent'],
                  mode='lines', name='Mémoire', line=dict(color='green')),
        row=2, col=1
    )
    
    # Disque
    fig_system.add_trace(
        go.Scatter(x=system_df['timestamp'], y=system_df['disk_percent'],
                  mode='lines', name='Disque', line=dict(color='red')),
        row=3, col=1
    )
    
    fig_system.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig_system, use_container_width=True)
else:
    st.info("Aucune donnée système disponible")

# 2. Métriques API
st.header("🚀 Métriques API")

api_query = f"""
SELECT timestamp, total_predictions, successful_predictions, 
       failed_predictions, avg_inference_time
FROM api_metrics 
WHERE timestamp > '{start_date.isoformat()}'
ORDER BY timestamp
"""

api_df = pd.read_sql(api_query, conn)

if not api_df.empty:
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_preds = api_df['total_predictions'].iloc[-1] if not api_df.empty else 0
        st.metric("Total Prédictions", f"{total_preds:,}")
    
    with col2:
        success_rate = (api_df['successful_predictions'].iloc[-1] / 
                       api_df['total_predictions'].iloc[-1] * 100) if api_df['total_predictions'].iloc[-1] > 0 else 0
        st.metric("Taux de Succès", f"{success_rate:.1f}%")
    
    with col3:
        avg_time = api_df['avg_inference_time'].iloc[-1] if not api_df.empty else 0
        st.metric("Temps Moyen", f"{avg_time:.3f}s")
    
    with col4:
        failed = api_df['failed_predictions'].iloc[-1] if not api_df.empty else 0
        st.metric("Échecs", failed)
    
    # Graphique des prédictions
    fig_api = go.Figure()
    fig_api.add_trace(go.Scatter(
        x=api_df['timestamp'], 
        y=api_df['total_predictions'].diff().fillna(0),
        mode='lines+markers',
        name='Prédictions/heure',
        line=dict(color='purple')
    ))
    
    fig_api.update_layout(
        title="Volume de Prédictions par Heure",
        xaxis_title="Temps",
        yaxis_title="Nombre de Prédictions",
        height=400
    )
    
    st.plotly_chart(fig_api, use_container_width=True)
    
    # Distribution des temps d'inférence
    if 'avg_inference_time' in api_df.columns:
        st.subheader("Distribution des Temps d'Inférence")
        
        fig_time = go.Figure(data=[go.Histogram(
            x=api_df['avg_inference_time'].dropna(),
            nbinsx=20,
            marker_color='orange'
        )])
        
        fig_time.update_layout(
            title="Distribution des Temps Moyens d'Inférence",
            xaxis_title="Temps (secondes)",
            yaxis_title="Fréquence",
            height=400
        )
        
        st.plotly_chart(fig_time, use_container_width=True)

# 3. Alertes et Statut
st.header("⚠️ Alertes")

# Vérifier les conditions d'alerte
alerts = []

if not system_df.empty:
    last_cpu = system_df['cpu_percent'].iloc[-1]
    last_memory = system_df['memory_percent'].iloc[-1]
    last_disk = system_df['disk_percent'].iloc[-1]
    
    if last_cpu > 80:
        alerts.append({"type": "danger", "message": f"CPU élevé: {last_cpu:.1f}%"})
    elif last_cpu > 60:
        alerts.append({"type": "warning", "message": f"CPU modéré: {last_cpu:.1f}%"})
    
    if last_memory > 85:
        alerts.append({"type": "danger", "message": f"Mémoire élevée: {last_memory:.1f}%"})
    
    if last_disk > 90:
        alerts.append({"type": "danger", "message": f"Disque presque plein: {last_disk:.1f}%"})

if not api_df.empty:
    last_failed = api_df['failed_predictions'].iloc[-1] - api_df['failed_predictions'].iloc[0] if len(api_df) > 1 else 0
    if last_failed > 10:
        alerts.append({"type": "danger", "message": f"{last_failed} échecs récents"})

# Afficher les alertes
if alerts:
    for alert in alerts:
        if alert["type"] == "danger":
            st.error(alert["message"])
        else:
            st.warning(alert["message"])
else:
    st.success("✅ Tous les systèmes fonctionnent normalement")

# 4. Métriques récapitulatives
st.header("📋 Résumé")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Dernières Valeurs")
    if not system_df.empty:
        st.dataframe(system_df.tail(10), use_container_width=True)

with col2:
    st.subheader("Statistiques")
    if not system_df.empty:
        stats_df = system_df[['cpu_percent', 'memory_percent', 'disk_percent']].describe()
        st.dataframe(stats_df, use_container_width=True)

# Rafraîchissement automatique
if st.sidebar.button("Rafraîchir"):
    st.rerun()

st.sidebar.info(f"Dernière mise à jour: {datetime.datetime.now().strftime('%H:%M:%S')}")

conn.close()
