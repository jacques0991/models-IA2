import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import sqlite3
from datetime import datetime, timedelta
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AlertManager:
    def __init__(self, config_path="monitoring/config/alerts_config.json"):
        self.config = self.load_config(config_path)
        self.sent_alerts = set()  # Pour éviter les doublons
        
    def load_config(self, config_path):
        """Charger la configuration des alertes"""
        default_config = {
            "email": {
                "enabled": False,
                "smtp_server": "smtp.gmail.com",
                "smtp_port": 587,
                "sender_email": "",
                "sender_password": "",
                "recipients": []
            },
            "slack": {
                "enabled": False,
                "webhook_url": ""
            },
            "thresholds": {
                "cpu_warning": 70,
                "cpu_critical": 85,
                "memory_warning": 80,
                "memory_critical": 90,
                "disk_warning": 85,
                "disk_critical": 95,
                "error_rate_warning": 5,  # %
                "error_rate_critical": 10  # %
            },
            "check_interval": 300  # secondes
        }
        
        try:
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                # Fusionner avec la config par défaut
                default_config.update(user_config)
                return default_config
        except FileNotFoundError:
            logger.warning(f"Fichier de configuration {config_path} non trouvé, utilisation des valeurs par défaut")
            return default_config
    
    def check_metrics(self):
        """Vérifier les métriques et générer des alertes"""
        alerts = []
        
        # Connexion à la base
        conn = sqlite3.connect("monitoring/metrics.db")
        cursor = conn.cursor()
        
        # Dernières métriques système
        cursor.execute("""
            SELECT cpu_percent, memory_percent, disk_percent
            FROM system_metrics
            ORDER BY timestamp DESC LIMIT 1
        """)
        
        system_row = cursor.fetchone()
        
        if system_row:
            cpu, memory, disk = system_row
            
            # Vérifier les seuils
            if cpu > self.config["thresholds"]["cpu_critical"]:
                alerts.append(("CRITICAL", f"CPU très élevé: {cpu}%"))
            elif cpu > self.config["thresholds"]["cpu_warning"]:
                alerts.append(("WARNING", f"CPU élevé: {cpu}%"))
            
            if memory > self.config["thresholds"]["memory_critical"]:
                alerts.append(("CRITICAL", f"Mémoire très élevée: {memory}%"))
            elif memory > self.config["thresholds"]["memory_warning"]:
                alerts.append(("WARNING", f"Mémoire élevée: {memory}%"))
            
            if disk > self.config["thresholds"]["disk_critical"]:
                alerts.append(("CRITICAL", f"Disque presque plein: {disk}%"))
            elif disk > self.config["thresholds"]["disk_warning"]:
                alerts.append(("WARNING", f"Disque élevé: {disk}%"))
        
        # Vérifier les métriques API
        cursor.execute("""
            SELECT total_predictions, failed_predictions
            FROM api_metrics
            ORDER BY timestamp DESC LIMIT 1
        """)
        
        api_row = cursor.fetchone()
        
        if api_row and api_row[0] > 0:
            total, failed = api_row
            error_rate = (failed / total) * 100
            
            if error_rate > self.config["thresholds"]["error_rate_critical"]:
                alerts.append(("CRITICAL", f"Taux d'erreur élevé: {error_rate:.1f}%"))
            elif error_rate > self.config["thresholds"]["error_rate_warning"]:
                alerts.append(("WARNING", f"Taux d'erreur modéré: {error_rate:.1f}%"))
        
        conn.close()
        return alerts
    
    def send_email_alert(self, subject, body):
        """Envoyer une alerte par email"""
        if not self.config["email"]["enabled"]:
            return False
        
        try:
            msg = MIMEMultipart()
            msg['From'] = self.config["email"]["sender_email"]
            msg['To'] = ", ".join(self.config["email"]["recipients"])
            msg['Subject'] = subject
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(self.config["email"]["smtp_server"], 
                                 self.config["email"]["smtp_port"])
            server.starttls()
            server.login(self.config["email"]["sender_email"],
                        self.config["email"]["sender_password"])
            
            server.send_message(msg)
            server.quit()
            
            logger.info(f"Alerte email envoyée: {subject}")
            return True
            
        except Exception as e:
            logger.error(f"Erreur envoi email: {e}")
            return False
    
    def send_slack_alert(self, message):
        """Envoyer une alerte Slack"""
        if not self.config["slack"]["enabled"]:
            return False
        
        try:
            import requests
            
            payload = {"text": message}
            response = requests.post(self.config["slack"]["webhook_url"],
                                   json=payload)
            
            if response.status_code == 200:
                logger.info(f"Alerte Slack envoyée")
                return True
            else:
                logger.error(f"Erreur Slack: {response.status_code}")
                return False
                
        except Exception as e:
            logger.error(f"Erreur envoi Slack: {e}")
            return False
    
    def send_alert(self, alert_type, message):
        """Envoyer une alerte"""
        alert_key = f"{alert_type}_{message}"
        
        # Éviter les doublons récents
        if alert_key in self.sent_alerts:
            return False
        
        subject = f"[{alert_type}] Fashion Classifier Alert"
        full_message = f"{message}\n\nTimestamp: {datetime.now()}"
        
        # Envoyer les alertes selon la configuration
        if alert_type == "CRITICAL":
            if self.config["email"]["enabled"]:
                self.send_email_alert(subject, full_message)
            if self.config["slack"]["enabled"]:
                self.send_slack_alert(f"🚨 {full_message}")
        else:  # WARNING
            if self.config["slack"]["enabled"]:
                self.send_slack_alert(f"⚠️ {full_message}")
        
        # Mémoriser l'alerte envoyée
        self.sent_alerts.add(alert_key)
        
        # Nettoyer les anciennes alertes (garder 1 heure)
        self.clean_old_alerts()
        
        return True
    
    def clean_old_alerts(self):
        """Nettoyer les alertes anciennes"""
        current_time = datetime.now()
        old_alerts = []
        
        for alert in list(self.sent_alerts):
            # Simplifié: on garde seulement les dernières 100 alertes
            if len(self.sent_alerts) > 100:
                old_alerts.append(alert)
        
        for alert in old_alerts:
            self.sent_alerts.remove(alert)
    
    def run(self):
        """Exécuter la surveillance continue"""
        import time
        
        logger.info("Démarrage du gestionnaire d'alertes")
        
        while True:
            try:
                alerts = self.check_metrics()
                
                for alert_type, message in alerts:
                    self.send_alert(alert_type, message)
                
                time.sleep(self.config["check_interval"])
                
            except Exception as e:
                logger.error(f"Erreur dans le gestionnaire d'alertes: {e}")
                time.sleep(60)

if __name__ == "__main__":
    alert_manager = AlertManager()
    alert_manager.run()
