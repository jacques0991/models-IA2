import time
import json
import psutil
import requests
import schedule
from datetime import datetime
import logging
import sqlite3
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MetricsCollector:
    def __init__(self, api_url="http://localhost:8000", db_path="monitoring/metrics.db"):
        self.api_url = api_url
        self.db_path = db_path
        self.setup_database()
    
    def setup_database(self):
        """Initialiser la base de données SQLite"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Table pour les métriques système
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                cpu_percent REAL,
                memory_percent REAL,
                disk_percent REAL,
                network_sent_mb REAL,
                network_recv_mb REAL
            )
        ''')
        
        # Table pour les métriques d'API
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS api_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                total_predictions INTEGER,
                successful_predictions INTEGER,
                failed_predictions INTEGER,
                avg_inference_time REAL,
                api_response_time REAL
            )
        ''')
        
        # Table pour les prédictions
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                predicted_class TEXT,
                confidence REAL,
                inference_time REAL
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def collect_system_metrics(self) -> Dict[str, Any]:
        """Collecter les métriques système"""
        return {
            "timestamp": datetime.now().isoformat(),
            "cpu_percent": psutil.cpu_percent(interval=1),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage('/').percent,
            "network_sent_mb": psutil.net_io_counters().bytes_sent / 1024 / 1024,
            "network_recv_mb": psutil.net_io_counters().bytes_recv / 1024 / 1024
        }
    
    def collect_api_metrics(self) -> Dict[str, Any]:
        """Collecter les métriques de l'API"""
        try:
            start_time = time.time()
            response = requests.get(f"{self.api_url}/metrics", timeout=5)
            response_time = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "timestamp": datetime.now().isoformat(),
                    "api_response_time": response_time,
                    **data["metrics"]
                }
            else:
                return {"error": f"API returned {response.status_code}"}
        except Exception as e:
            logger.error(f"Erreur collecte API: {e}")
            return {"error": str(e)}
    
    def save_metrics(self, system_metrics: Dict, api_metrics: Dict):
        """Sauvegarder les métriques en base"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Sauvegarder métriques système
        cursor.execute('''
            INSERT INTO system_metrics 
            (timestamp, cpu_percent, memory_percent, disk_percent, network_sent_mb, network_recv_mb)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            system_metrics["timestamp"],
            system_metrics["cpu_percent"],
            system_metrics["memory_percent"],
            system_metrics["disk_percent"],
            system_metrics["network_sent_mb"],
            system_metrics["network_recv_mb"]
        ))
        
        # Sauvegarder métriques API si pas d'erreur
        if "error" not in api_metrics:
            cursor.execute('''
                INSERT INTO api_metrics 
                (timestamp, total_predictions, successful_predictions, failed_predictions, avg_inference_time, api_response_time)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                api_metrics["timestamp"],
                api_metrics.get("total_predictions", 0),
                api_metrics.get("successful_predictions", 0),
                api_metrics.get("failed_predictions", 0),
                api_metrics.get("avg_inference_time", 0),
                api_metrics.get("api_response_time", 0)
            ))
        
        conn.commit()
        conn.close()
    
    def collect_and_save(self):
        """Collecter et sauvegarder toutes les métriques"""
        logger.info("Collecte des métriques...")
        
        system_metrics = self.collect_system_metrics()
        api_metrics = self.collect_api_metrics()
        
        self.save_metrics(system_metrics, api_metrics)
        logger.info("Métriques sauvegardées")
    
    def run(self, interval_minutes=5):
        """Lancer la collecte périodique"""
        schedule.every(interval_minutes).minutes.do(self.collect_and_save)
        
        logger.info(f"Collecteur démarré - intervalle: {interval_minutes} minutes")
        
        while True:
            schedule.run_pending()
            time.sleep(1)

if __name__ == "__main__":
    collector = MetricsCollector()
    collector.run(interval_minutes=5)
