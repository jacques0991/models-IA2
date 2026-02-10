#!/bin/bash

# deploy.sh - Déploiement Fashion Classifier en production
set -e  # Arrêter en cas d'erreur

echo "🚀 DÉPLOIEMENT FASHION CLASSIFIER"
echo "================================"

# Variables
APP_NAME="fashion-classifier"
APP_DIR="/opt/$APP_NAME"
USER="savin"
LOG_DIR="/var/log/$APP_NAME"
SERVICE_FILE="/etc/systemd/system/$APP_NAME.service"

# 1. Installation des dépendances système
echo "1. Installation des dépendances..."
sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-venv nginx

# 2. Création des répertoires
echo "2. Création des répertoires..."
sudo mkdir -p $APP_DIR $LOG_DIR
sudo chown -R $USER:$USER $APP_DIR $LOG_DIR

# 3. Copie des fichiers
echo "3. Copie des fichiers de l'application..."
cp -r ~/fashion-classifier-production/* $APP_DIR/
cd $APP_DIR

# 4. Vérification du modèle
echo "4. Vérification du modèle..."
if [ ! -f "model/fashion_model.keras" ]; then
    echo "❌ Modèle non trouvé. Vérifiez que fashion_model.keras existe dans model/"
    exit 1
fi

MODEL_SIZE=$(stat -c%s "model/fashion_model.keras")
echo "✅ Modèle trouvé: model/fashion_model.keras ($MODEL_SIZE octets)"

# 5. Création de l'environnement virtuel
echo "5. Création de l'environnement virtuel..."
python3 -m venv venv
source venv/bin/activate

# 6. Installation des dépendances Python
echo "6. Installation des dépendances Python..."
pip install --upgrade pip

# Si requirements.txt existe, l'utiliser
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    # Sinon installer les dépendances manuellement
    pip install tensorflow flask pillow numpy gunicorn
fi

# 7. Test rapide du modèle
echo "7. Test rapide du modèle..."
python3 -c "
import tensorflow as tf
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

print('🧪 Test de chargement du modèle...')
try:
    model = tf.keras.models.load_model('model/fashion_model.keras')
    print(f'✅ Modèle chargé avec succès')
    print(f'📊 Architecture: {model.summary()}')
except Exception as e:
    print(f'❌ Erreur de chargement: {e}')
    exit(1)
"

# 8. Test de l'application
echo "8. Test de l'application..."
python3 -c "
from app import app
print('✅ Application Flask importée avec succès')
"

# 9. Configuration du service systemd
echo "9. Configuration du service systemd..."
sudo tee $SERVICE_FILE > /dev/null << SERVICE
[Unit]
Description=Fashion Classifier API
After=network.target

[Service]
Type=simple
User=$USER
Group=$USER
WorkingDirectory=$APP_DIR
Environment="PATH=$APP_DIR/venv/bin"
Environment="CUDA_VISIBLE_DEVICES=-1"
Environment="TF_CPP_MIN_LOG_LEVEL=3"
ExecStart=$APP_DIR/venv/bin/gunicorn \
    --workers=2 \
    --bind=0.0.0.0:8000 \
    --timeout=120 \
    app:app
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
SERVICE

# 10. Activation du service
echo "10. Activation du service..."
sudo systemctl daemon-reload
sudo systemctl enable $APP_NAME
sudo systemctl start $APP_NAME

# 11. Vérification
echo "11. Vérification du déploiement..."
sleep 5

if sudo systemctl is-active --quiet $APP_NAME; then
    echo "✅ Service démarré avec succès"
else
    echo "❌ Service non démarré. Voir les logs:"
    sudo journalctl -u $APP_NAME -n 20
    exit 1
fi

# 12. Test de l'API
echo "12. Test de l'API..."
if curl -s http://localhost:8000/health > /dev/null; then
    echo "✅ API accessible sur http://localhost:8000"
else
    echo "❌ API inaccessible. Vérifiez:"
    echo "  sudo journalctl -u $APP_NAME -f"
    exit 1
fi

# 13. Configuration Nginx (optionnel)
echo -n "📋 Configurer Nginx comme reverse proxy? (o/n): "
read -n 1 -r
echo
if [[ $REPLY =~ ^[Oo]$ ]]; then
    echo "Configuration de Nginx..."
    sudo tee /etc/nginx/sites-available/$APP_NAME > /dev/null << NGINX
server {
    listen 80;
    server_name _;
    
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
    }
}
NGINX

    sudo ln -sf /etc/nginx/sites-available/$APP_NAME /etc/nginx/sites-enabled/
    sudo rm -f /etc/nginx/sites-enabled/default
    sudo systemctl restart nginx
    
    IP=\$(hostname -I | awk '{print \$1}')
    echo "🌐 Application accessible sur: http://\$IP"
fi

echo ""
echo "🎉 DÉPLOIEMENT RÉUSSI !"
echo "====================="
echo "📌 Informations:"
echo "   Service: fashion-classifier"
echo "   Port: 8000"
echo "   Health: http://localhost:8000/health"
echo ""
echo "🔧 Commandes utiles:"
echo "   sudo systemctl status $APP_NAME"
echo "   sudo journalctl -u $APP_NAME -f"
echo "   sudo systemctl restart $APP_NAME"
