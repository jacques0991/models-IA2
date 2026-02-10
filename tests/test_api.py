import requests
import time
import json
import pytest
from concurrent.futures import ThreadPoolExecutor

class TestProductionAPI:
    BASE_URL = "http://localhost:8000"
    
    def test_health_endpoint(self):
        """Test du endpoint de santé"""
        response = requests.get(f"{self.BASE_URL}/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data
        print("✅ Health endpoint OK")
    
    def test_model_info(self):
        """Test des infos du modèle"""
        response = requests.get(f"{self.BASE_URL}/model/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "classes" in data
        assert len(data["classes"]) == 10
        print("✅ Model info OK")
    
    def test_single_prediction(self):
        """Test d'une prédiction simple"""
        # Créer une image test (noir)
        import numpy as np
        from PIL import Image
        import io
        
        # Image 28x28 noir
        test_image = np.zeros((28, 28), dtype=np.uint8)
        img = Image.fromarray(test_image)
        
        # Convertir en bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_bytes = img_bytes.getvalue()
        
        # Envoyer la requête
        files = {'file': ('test.png', img_bytes, 'image/png')}
        response = requests.post(f"{self.BASE_URL}/predict", files=files)
        
        assert response.status_code == 200
        
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
        print("✅ Single prediction OK")
    
    def test_load_testing(self):
        """Test de charge"""
        print("🧪 Test de charge...")
        
        def make_request():
            try:
                files = {'file': ('test.png', b'fake', 'image/png')}
                response = requests.post(f"{self.BASE_URL}/predict", 
                                       files=files, timeout=5)
                return response.status_code
            except:
                return 0
        
        # 20 requêtes simultanées
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=20) as executor:
            results = list(executor.map(lambda x: make_request(), range(50)))
        
        end_time = time.time()
        
        successful = sum(1 for r in results if r == 200)
        success_rate = (successful / len(results)) * 100
        
        print(f"   Requêtes: {len(results)}")
        print(f"   Succès: {successful}")
        print(f"   Taux de succès: {success_rate:.1f}%")
        print(f"   Temps total: {end_time - start_time:.2f}s")
        
        assert success_rate > 80, f"Taux de succès trop bas: {success_rate}%"
        print("✅ Load test OK")
    
    def test_metrics_endpoint(self):
        """Test du endpoint de métriques"""
        response = requests.get(f"{self.BASE_URL}/metrics")
        assert response.status_code == 200
        
        data = response.json()
        assert "metrics" in data
        assert "system" in data
        print("✅ Metrics endpoint OK")

if __name__ == "__main__":
    tester = TestProductionAPI()
    
    print("🧪 Lancement des tests de production...")
    
    tests = [
        tester.test_health_endpoint,
        tester.test_model_info,
        tester.test_single_prediction,
        tester.test_metrics_endpoint,
        tester.test_load_testing
    ]
    
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"❌ Test échoué: {e}")
            raise
    
    print("🎉 Tous les tests sont passés!")
