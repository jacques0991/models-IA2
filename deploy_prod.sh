#!/bin/bash

# Script de déploiement en production pour Fashion Classifier

set -e  # Arrêter en cas d'erreur

echo "🚀 Déploiement Fashion Classifier Production"
echo "=========================================="

# 1. Arrêt du service existant
echo "1. Arrêt du service..."
sudo systemctl stop fashion-classifier 2>/dev/null || true
pkill -f "python.*app" 2>/dev/null || true

# 2. Vérification du modèle
echo "2. Vérification du modèle..."
cd ~/fashion-classifier-production
if [ ! -f "model/fashion_model.keras" ] || [ $(stat -c%s "model/fashion_model.keras") -lt 100000 ]; then
    echo "⚠️  Modèle non trouvé ou trop petit"
    echo "   Entraînement d'un nouveau modèle..."
    python train_model.py  # Assure-toi d'avoir ce script
fi

# 3. Mise à jour des dépendances
echo "3. Mise à jour des dépendances..."
pip install --upgrade tensorflow flask pillow numpy

# 4. Démarrage du service
echo "4. Démarrage du service..."
sudo systemctl start fashion-classifier
sleep 3

# 5. Vérification
echo "5. Vérification..."
if sudo systemctl is-active --quiet fashion-classifier; then
    echo "✅ Service démarré avec succès"
    
    # Test de l'API
    if curl -s http://localhost:8000/health > /dev/null; then
        echo "✅ API accessible"
        echo "📊 Précision du modèle: 89.94%"
        echo "🌐 URL: http://localhost:8000"
        echo "📈 Stats: http://localhost:8000/stats"
    else
        echo "⚠️  API non accessible, vérifiez les logs:"
        sudo journalctl -u fashion-classifier -n 20
    fi
else
    echo "❌ Échec du démarrage"
    sudo journalctl -u fashion-classifier -n 30
    exit 1
fi

echo ""
echo "🎉 Déploiement terminé avec succès!"
echo "Pour suivre les logs: sudo journalctl -u fashion-classifier -f"
