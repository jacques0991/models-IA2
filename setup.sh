#!/bin/bash

echo "🔧 Configuration de l'environnement..."

# Créer la structure de dossiers
echo "📁 Création des dossiers..."
mkdir -p monitoring config model/backup logs

# Créer requirements.txt
echo "📦 Création du fichier requirements.txt..."
cat > monitoring/requirements.txt << 'EOF'
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
scikit-learn>=0.24.0
tensorflow>=2.6.0
requests>=2.26.0
python-dotenv>=0.19.0
EOF

# Créer .env.example
echo "⚙️ Création du fichier .env.example..."
cat > config/.env.example << 'EOF'
DEBUG=False
SECRET_KEY=change_this_in_production
MODEL_PATH=model/fashion_model.h5
API_HOST=0.0.0.0
API_PORT=8000
EOF

# Installer les dépendances
echo "📥 Installation des dépendances..."
python -m pip install --upgrade pip
pip install -r monitoring/requirements.txt --user

# Copier .env.example vers .env
echo "📄 Copie des fichiers de configuration..."
cp config/.env.example config/.env 2>/dev/null || true

echo "✅ Configuration terminée !"
