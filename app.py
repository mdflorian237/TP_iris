# app.py - API Flask pour la classification des Iris
from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd
from flask_cors import CORS  # Pour autoriser les requêtes cross-origin

# Initialiser l'application Flask
app = Flask(__name__)
CORS(app)  # Autoriser les requêtes depuis d'autres origines (Streamlit)

# Charger le modèle et le scaler
print("🔄 Chargement du modèle...")
try:
    with open('iris_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✅ Modèle et scaler chargés avec succès !")
except Exception as e:
    print(f"❌ Erreur lors du chargement : {e}")
    model = None
    scaler = None

# Noms des colonnes attendues
FEATURE_NAMES = ['sepal length (cm)', 'sepal width (cm)', 
                 'petal length (cm)', 'petal width (cm)']

# Mapping des espèces
SPECIES_MAP = {
    0: 'setosa',
    1: 'versicolor', 
    2: 'virginica'
}

@app.route('/')
def home():
    """Page d'accueil de l'API"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>API Classification Iris</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 {
                color: #2c3e50;
            }
            .endpoint {
                background: #f8f9fa;
                padding: 15px;
                border-left: 4px solid #3498db;
                margin: 15px 0;
            }
            code {
                background: #2c3e50;
                color: white;
                padding: 2px 6px;
                border-radius: 4px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌺 API Classification des Fleurs Iris</h1>
            <p>Cette API permet de classifier les fleurs Iris en trois espèces :</p>
            <ul>
                <li><strong>setosa</strong></li>
                <li><strong>versicolor</strong></li>
                <li><strong>virginica</strong></li>
            </ul>
            
            <h2>📡 Endpoints disponibles</h2>
            
            <div class="endpoint">
                <h3>GET /health</h3>
                <p>Vérifier l'état de l'API</p>
                <code>curl http://localhost:5000/health</code>
            </div>
            
            <div class="endpoint">
                <h3>POST /predict</h3>
                <p>Faire une prédiction</p>
                <p><strong>Format JSON attendu :</strong></p>
                <pre>
{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}
                </pre>
            </div>
            
            <div class="endpoint">
                <h3>GET /features</h3>
                <p>Obtenir la liste des features attendues</p>
                <code>curl http://localhost:5000/features</code>
            </div>
            
            <h2>🔗 Utilisation avec Streamlit</h2>
            <p>Une interface utilisateur est disponible sur : <a href="http://localhost:8501">http://localhost:8501</a></p>
            
            <footer>
                <p>TP Classification Iris - Apprentissage Automatique</p>
            </footer>
        </div>
    </body>
    </html>
    """

@app.route('/health', methods=['GET'])
def health_check():
    """Vérifier que l'API fonctionne"""
    if model is not None and scaler is not None:
        return jsonify({
            'status': 'healthy',
            'message': 'API et modèle opérationnels',
            'model_type': str(type(model).__name__)
        }), 200
    else:
        return jsonify({
            'status': 'unhealthy',
            'message': 'Modèle non chargé'
        }), 500

@app.route('/features', methods=['GET'])
def get_features():
    """Retourner la liste des features attendues"""
    return jsonify({
        'features': FEATURE_NAMES,
        'description': 'Mesures en centimètres',
        'species': list(SPECIES_MAP.values())
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Faire une prédiction à partir des données fournies"""
    try:
        # Vérifier si le modèle est chargé
        if model is None or scaler is None:
            return jsonify({
                'error': 'Modèle non chargé',
                'message': 'Veuillez vérifier que les fichiers .pkl existent'
            }), 500
        
        # Récupérer les données JSON
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'Aucune donnée fournie',
                'message': 'Veuillez envoyer des données au format JSON'
            }), 400
        
        # Vérifier les champs requis
        required_fields = ['sepal_length', 'sepal_width', 
                          'petal_length', 'petal_width']
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'error': 'Champs manquants',
                'missing': missing_fields,
                'required': required_fields
            }), 400
        
        # Préparer les données
        features = np.array([[
            float(data['sepal_length']),
            float(data['sepal_width']),
            float(data['petal_length']),
            float(data['petal_width'])
        ]])
        
        # Normaliser les features
        features_scaled = scaler.transform(features)
        
        # Faire la prédiction
        prediction = model.predict(features_scaled)
        probabilities = model.predict_proba(features_scaled)
        
        # Formater la réponse
        response = {
            'prediction': prediction[0],
            'probabilities': {
                'setosa': float(probabilities[0][0]),
                'versicolor': float(probabilities[0][1]),
                'virginica': float(probabilities[0][2])
            },
            'features': {
                'sepal_length': float(data['sepal_length']),
                'sepal_width': float(data['sepal_width']),
                'petal_length': float(data['petal_length']),
                'petal_width': float(data['petal_width'])
            },
            'confidence': float(np.max(probabilities))
        }
        
        return jsonify(response), 200
    
    except ValueError as e:
        return jsonify({
            'error': 'Format de données incorrect',
            'message': 'Assurez-vous que toutes les valeurs sont numériques',
            'details': str(e)
        }), 400
    
    except Exception as e:
        return jsonify({
            'error': 'Erreur interne du serveur',
            'message': str(e)
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Faire des prédictions pour plusieurs observations"""
    try:
        data = request.get_json()
        
        if not data or 'observations' not in data:
            return jsonify({
                'error': 'Format incorrect',
                'message': 'Envoyez {"observations": [liste de données]}'
            }), 400
        
        observations = data['observations']
        results = []
        
        for obs in observations:
            features = np.array([[
                float(obs['sepal_length']),
                float(obs['sepal_width']),
                float(obs['petal_length']),
                float(obs['petal_width'])
            ]])
            
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)
            probabilities = model.predict_proba(features_scaled)
            
            results.append({
                'prediction': prediction[0],
                'confidence': float(np.max(probabilities[0])),
                'probabilities': {
                    'setosa': float(probabilities[0][0]),
                    'versicolor': float(probabilities[0][1]),
                    'virginica': float(probabilities[0][2])
                }
            })
        
        return jsonify({
            'count': len(results),
            'results': results
        }), 200
    
    except Exception as e:
        return jsonify({
            'error': 'Erreur lors du traitement batch',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    print("🚀 Démarrage de l'API Flask...")
    print("📊 Accédez à l'interface web : http://localhost:5000")
    print("🔮 Endpoint de prédiction : http://localhost:5000/predict")
    print("\nPour arrêter l'API : Ctrl+C")
    app.run(debug=True, host='0.0.0.0', port=5000)