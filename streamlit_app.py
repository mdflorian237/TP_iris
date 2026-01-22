# streamlit_app.py - Interface utilisateur pour la classification Iris
import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import json

# Configuration de la page
st.set_page_config(
    page_title="Classification des Fleurs Iris",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f8f9fa;
        border-left: 5px solid #3498db;
        margin: 10px 0;
    }
    .species-setosa { color: #2ecc71; font-weight: bold; }
    .species-versicolor { color: #3498db; font-weight: bold; }
    .species-virginica { color: #e74c3c; font-weight: bold; }
    .stButton button {
        width: 100%;
        background-color: #3498db;
        color: white;
        font-weight: bold;
    }
    .feature-input {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<h1 class="main-header">🌸 Classification des Fleurs Iris</h1>', unsafe_allow_html=True)

# Sidebar avec les paramètres
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/5/56/Kosaciec_szczecinkowaty_Iris_setosa.jpg/320px-Kosaciec_szczecinkowaty_Iris_setosa.jpg", 
             caption="Iris Setosa", use_column_width=True)
    
    st.markdown("### 🔧 Paramètres de l'API")
    api_url = st.text_input(
        "URL de l'API Flask",
        value="http://localhost:5000",
        help="URL où tourne l'API Flask"
    )
    
    st.markdown("---")
    st.markdown("### 📝 Saisie des caractéristiques")
    
    # Conteneur pour les inputs
    with st.container():
        st.markdown('<div class="feature-input">', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            sepal_length = st.slider(
                "Longueur du sépale (cm)", 
                min_value=4.0, max_value=8.0, 
                value=5.8, step=0.1,
                help="Entre 4.0 et 8.0 cm"
            )
            
            petal_length = st.slider(
                "Longueur du pétale (cm)", 
                min_value=1.0, max_value=7.0, 
                value=4.0, step=0.1,
                help="Entre 1.0 et 7.0 cm"
            )
        
        with col2:
            sepal_width = st.slider(
                "Largeur du sépale (cm)", 
                min_value=2.0, max_value=4.5, 
                value=3.0, step=0.1,
                help="Entre 2.0 et 4.5 cm"
            )
            
            petal_width = st.slider(
                "Largeur du pétale (cm)", 
                min_value=0.1, max_value=2.5, 
                value=1.2, step=0.1,
                help="Entre 0.1 et 2.5 cm"
            )
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Bouton de prédiction
    predict_button = st.button("🔮 Prédire l'espèce", type="primary", use_container_width=True)
    
    st.markdown("---")
    
    # Exemples prédéfinis
    st.markdown("### 📋 Exemples rapides")
    
    examples = {
        "Iris Setosa": {"sl": 5.1, "sw": 3.5, "pl": 1.4, "pw": 0.2},
        "Iris Versicolor": {"sl": 6.0, "sw": 2.7, "pl": 5.1, "pw": 1.6},
        "Iris Virginica": {"sl": 6.3, "sw": 3.3, "pl": 6.0, "pw": 2.5}
    }
    
    for name, values in examples.items():
        if st.button(f"Charger {name}", key=name):
            st.session_state.sepal_length = values["sl"]
            st.session_state.sepal_width = values["sw"]
            st.session_state.petal_length = values["pl"]
            st.session_state.petal_width = values["pw"]
            st.rerun()

# Fonction pour tester la connexion à l'API
def test_api_connection():
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, f"Erreur {response.status_code}"
    except requests.exceptions.ConnectionError:
        return False, "Impossible de se connecter à l'API"
    except Exception as e:
        return False, str(e)

# Fonction pour faire une prédiction
def make_prediction(sepal_length, sepal_width, petal_length, petal_width):
    data = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }
    
    try:
        response = requests.post(f"{api_url}/predict", json=data, timeout=10)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.json()
    except Exception as e:
        return False, {"error": str(e)}

# Contenu principal
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prédiction", "📊 Visualisation", "📚 À propos", "🛠️ API"])

with tab1:
    # Vérification de la connexion API
    with st.spinner("Vérification de la connexion à l'API..."):
        api_connected, api_status = test_api_connection()
    
    if not api_connected:
        st.error(f"⚠️ Impossible de se connecter à l'API : {api_status}")
        st.info("""
        **Pour résoudre ce problème :**
        1. Assurez-vous que l'API Flask est en cours d'exécution
        2. Exécutez dans un terminal : `python app.py`
        3. Vérifiez que l'URL est correcte
        4. Assurez-vous que les fichiers `iris_model.pkl` et `scaler.pkl` sont présents
        """)
        
        if st.button("🔄 Réessayer la connexion"):
            st.rerun()
    else:
        st.success(f"✅ Connecté à l'API : {api_status.get('model_type', 'Modèle KNN')}")
        
        # Afficher les caractéristiques actuelles
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📏 Mesures saisies")
            
            metrics_data = {
                "Caractéristique": ["Sépale (longueur)", "Sépale (largeur)", 
                                   "Pétale (longueur)", "Pétale (largeur)"],
                "Valeur (cm)": [sepal_length, sepal_width, petal_length, petal_width],
                "Unité": ["cm", "cm", "cm", "cm"]
            }
            
            df_metrics = pd.DataFrame(metrics_data)
            st.dataframe(df_metrics, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("### 📈 Radar des caractéristiques")
            
            # Graphique radar
            fig_radar = go.Figure()
            
            fig_radar.add_trace(go.Scatterpolar(
                r=[sepal_length, sepal_width, petal_length, petal_width],
                theta=['Long. Sépale', 'Larg. Sépale', 'Long. Pétale', 'Larg. Pétale'],
                fill='toself',
                name='Votre fleur',
                line_color='blue'
            ))
            
            # Ajouter des références (moyennes par espèce)
            species_refs = {
                'Setosa': [5.01, 3.43, 1.46, 0.25],
                'Versicolor': [5.94, 2.77, 4.26, 1.33],
                'Virginica': [6.59, 2.97, 5.55, 2.03]
            }
            
            for species, values in species_refs.items():
                fig_radar.add_trace(go.Scatterpolar(
                    r=values,
                    theta=['Long. Sépale', 'Larg. Sépale', 'Long. Pétale', 'Larg. Pétale'],
                    name=species,
                    line=dict(width=1, dash='dash')
                ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 8]
                    )
                ),
                showlegend=True,
                height=300
            )
            
            st.plotly_chart(fig_radar, use_container_width=True)
        
        # Bouton de prédiction
        if predict_button:
            with st.spinner("🔍 Analyse en cours..."):
                success, result = make_prediction(sepal_length, sepal_width, 
                                                 petal_length, petal_width)
            
            if success:
                prediction = result['prediction']
                probabilities = result['probabilities']
                confidence = result['confidence'] * 100
                
                # Affichage de la prédiction
                st.markdown("---")
                
                # Header de résultat
                col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
                
                with col_res2:
                    st.markdown(f"### 🌺 Résultat de la prédiction")
                    
                    # Émoji et couleur selon l'espèce
                    species_config = {
                        'setosa': {'emoji': '🟢', 'class': 'species-setosa'},
                        'versicolor': {'emoji': '🔵', 'class': 'species-versicolor'},
                        'virginica': {'emoji': '🔴', 'class': 'species-virginica'}
                    }
                    
                    config = species_config.get(prediction, {'emoji': '🌸', 'class': ''})
                    
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h2 style="text-align: center;">
                            {config['emoji']} <span class="{config['class']}">{prediction.upper()}</span>
                        </h2>
                        <p style="text-align: center; font-size: 1.2rem;">
                            Confiance : <strong>{confidence:.1f}%</strong>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Graphique des probabilités
                st.markdown("#### 📊 Probabilités par espèce")
                
                prob_df = pd.DataFrame({
                    'Espèce': list(probabilities.keys()),
                    'Probabilité': list(probabilities.values())
                })
                
                fig_proba = px.bar(prob_df, x='Espèce', y='Probabilité',
                                  color='Espèce',
                                  color_discrete_map={
                                      'setosa': '#2ecc71',
                                      'versicolor': '#3498db',
                                      'virginica': '#e74c3c'
                                  },
                                  text_auto='.1%')
                
                fig_proba.update_layout(
                    yaxis_tickformat=',.0%',
                    yaxis_range=[0, 1],
                    height=400
                )
                
                fig_proba.update_traces(texttemplate='%{text}', textposition='outside')
                
                col_prob1, col_prob2 = st.columns([2, 1])
                
                with col_prob1:
                    st.plotly_chart(fig_proba, use_container_width=True)
                
                with col_prob2:
                    st.markdown("#### 📋 Détails")
                    
                    for species, prob in probabilities.items():
                        progress_value = float(prob)
                        st.write(f"**{species.capitalize()}**")
                        st.progress(progress_value, 
                                   text=f"{progress_value:.1%}")
                    
                    # Informations sur l'espèce prédite
                    species_info = {
                        'setosa': {
                            'desc': "Petite fleur, pétales courts et larges, originaire d'Asie et d'Amérique du Nord.",
                            'habitat': "Zones humides et marécageuses"
                        },
                        'versicolor': {
                            'desc': "Fleur de taille moyenne, couleur variable, originaire d'Amérique du Nord.",
                            'habitat': "Bords de rivières et étangs"
                        },
                        'virginica': {
                            'desc': "Grande fleur, pétales longs et étroits, originaire de l'est de l'Amérique du Nord.",
                            'habitat': "Prairies humides"
                        }
                    }
                    
                    info = species_info.get(prediction, {})
                    if info:
                        with st.expander(f"ℹ️ À propos de l'Iris {prediction}"):
                            st.write(f"**Description :** {info['desc']}")
                            st.write(f"**Habitat :** {info['habitat']}")
                
                # Section technique
                with st.expander("🔍 Détails techniques"):
                    st.json(result)
                    
            else:
                st.error(f"Erreur lors de la prédiction : {result.get('error', 'Erreur inconnue')}")

with tab2:
    st.markdown("## 📊 Visualisation des données")
    
    # Charger les données Iris pour la visualisation
    from sklearn.datasets import load_iris
    iris_viz = load_iris()
    df_viz = pd.DataFrame(iris_viz.data, columns=iris_viz.feature_names)
    df_viz['species'] = iris_viz.target_names[iris_viz.target]
    
    col_viz1, col_viz2 = st.columns(2)
    
    with col_viz1:
        st.markdown("### Nuage de points interactif")
        
        # Sélection des axes
        x_axis = st.selectbox("Axe X", iris_viz.feature_names, index=0, key="viz_x")
        y_axis = st.selectbox("Axe Y", iris_viz.feature_names, index=2, key="viz_y")
        
        # Graphique interactif avec plotly
        fig_scatter = px.scatter(df_viz, x=x_axis, y=y_axis,
                                color='species',
                                color_discrete_map={
                                    'setosa': '#2ecc71',
                                    'versicolor': '#3498db',
                                    'virginica': '#e74c3c'
                                },
                                hover_data=iris_viz.feature_names,
                                title=f"{y_axis} vs {x_axis}")
        
        # Ajouter le point de l'utilisateur si une prédiction a été faite
        if 'result' in locals() and success:
            fig_scatter.add_scatter(
                x=[sepal_length if x_axis == 'sepal length (cm)' else 
                  sepal_width if x_axis == 'sepal width (cm)' else
                  petal_length if x_axis == 'petal length (cm)' else petal_width],
                y=[sepal_length if y_axis == 'sepal length (cm)' else 
                  sepal_width if y_axis == 'sepal width (cm)' else
                  petal_length if y_axis == 'petal length (cm)' else petal_width],
                mode='markers',
                marker=dict(size=15, color='black', symbol='star'),
                name='Votre fleur'
            )
        
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col_viz2:
        st.markdown("### Distribution des caractéristiques")
        
        feature_to_plot = st.selectbox(
            "Sélectionnez une caractéristique",
            iris_viz.feature_names,
            key="dist_feature"
        )
        
        fig_hist = px.histogram(df_viz, x=feature_to_plot,
                               color='species',
                               color_discrete_map={
                                   'setosa': '#2ecc71',
                                   'versicolor': '#3498db',
                                   'virginica': '#e74c3c'
                               },
                               marginal="box",
                               nbins=20,
                               title=f"Distribution de {feature_to_plot}")
        
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # Matrice de corrélation
    st.markdown("### 🔗 Matrice de corrélation")
    
    corr_matrix = df_viz.iloc[:, :4].corr()
    
    fig_corr = px.imshow(corr_matrix,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale='RdBu',
                        title="Corrélations entre les caractéristiques")
    
    st.plotly_chart(fig_corr, use_container_width=True)

with tab3:
    st.markdown("## 📚 À propos de ce projet")
    
    col_about1, col_about2 = st.columns(2)
    
    with col_about1:
        st.markdown("""
        ### 🌺 Le jeu de données Iris
        
        **Historique :**
        - Collecté par Edgar Anderson (1935)
        - Popularisé par Ronald Fisher (1936)
        - Devenu le "Hello World" du Machine Learning
        
        **Caractéristiques :**
        - 150 observations
        - 3 espèces : setosa, versicolor, virginica
        - 4 mesures par fleur (en cm)
        
        **Variables :**
        1. Sepal Length (Longueur du sépale)
        2. Sepal Width (Largeur du sépale)
        3. Petal Length (Longueur du pétale)
        4. Petal Width (Largeur du pétale)
        """)
    
    with col_about2:
        st.markdown("""
        ### 🧠 Le modèle de classification
        
        **Algorithme utilisé :** K-Nearest Neighbors (KNN)
        
        **Paramètres :**
        - Nombre de voisins (k) : 3
        - Distance : Euclidienne
        - Validation croisée : 5 folds
        
        **Performance :**
        - Exactitude : >95%
        - Temps d'entraînement : <1 seconde
        - Prédiction : <100ms
        
        **Stack technique :**
        - Backend : Flask (Python)
        - Frontend : Streamlit
        - Modèle : Scikit-learn
        - Visualisation : Plotly
        """)
    
    st.markdown("---")
    
    st.markdown("### 📖 Références")
    
    ref_col1, ref_col2, ref_col3 = st.columns(3)
    
    with ref_col1:
        st.markdown("""
        **Documentation :**
        - [Scikit-learn](https://scikit-learn.org/)
        - [Streamlit](https://docs.streamlit.io/)
        - [Flask](https://flask.palletsprojects.com/)
        """)
    
    with ref_col2:
        st.markdown("""
        **Sources des données :**
        - [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/iris)
        - [Kaggle Dataset](https://www.kaggle.com/datasets/uciml/iris)
        """)
    
    with ref_col3:
        st.markdown("""
        **Articles scientifiques :**
        - Fisher, R.A. (1936). The use of multiple measurements
        - Anderson, E. (1935). The irises of the Gaspé Peninsula
        """)

with tab4:
    st.markdown("## 🛠️ Documentation de l'API")
    
    # Tester l'API
    if st.button("🔄 Tester la connexion API", key="test_api"):
        with st.spinner("Test en cours..."):
            connected, status = test_api_connection()
        
        if connected:
            st.success("✅ API connectée avec succès !")
            st.json(status)
        else:
            st.error(f"❌ Erreur : {status}")
    
    st.markdown("---")
    
    st.markdown("### 📡 Endpoints disponibles")
    
    # Endpoint /health
    with st.expander("GET /health - Vérification de l'état"):
        st.code("""
        curl http://localhost:5000/health
        
        Réponse :
        {
          "status": "healthy",
          "message": "API et modèle opérationnels",
          "model_type": "KNeighborsClassifier"
        }
        """, language="bash")
    
    # Endpoint /predict
    with st.expander("POST /predict - Faire une prédiction"):
        st.code("""
        curl -X POST http://localhost:5000/predict \\
          -H "Content-Type: application/json" \\
          -d '{
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
          }'
        
        Réponse :
        {
          "prediction": "setosa",
          "probabilities": {
            "setosa": 0.98,
            "versicolor": 0.02,
            "virginica": 0.00
          },
          "confidence": 0.98
        }
        """, language="bash")
    
    # Endpoint /batch_predict
    with st.expander("POST /batch_predict - Prédictions multiples"):
        st.code("""
        curl -X POST http://localhost:5000/batch_predict \\
          -H "Content-Type: application/json" \\
          -d '{
            "observations": [
              {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
              },
              {
                "sepal_length": 6.0,
                "sepal_width": 2.7,
                "petal_length": 5.1,
                "petal_width": 1.6
              }
            ]
          }'
        """, language="bash")
    
    st.markdown("---")
    
    # Tester l'API directement depuis l'interface
    st.markdown("### 🧪 Tester l'API")
    
    test_col1, test_col2 = st.columns(2)
    
    with test_col1:
        test_sl = st.number_input("Sepal Length", value=5.1, key="test_sl")
        test_sw = st.number_input("Sepal Width", value=3.5, key="test_sw")
    
    with test_col2:
        test_pl = st.number_input("Petal Length", value=1.4, key="test_pl")
        test_pw = st.number_input("Petal Width", value=0.2, key="test_pw")
    
    if st.button("🚀 Tester cette requête", key="test_request"):
        with st.spinner("Envoi de la requête..."):
            success, result = make_prediction(test_sl, test_sw, test_pl, test_pw)
        
        if success:
            st.success("✅ Requête réussie !")
            
            col_res1, col_res2 = st.columns(2)
            
            with col_res1:
                st.markdown("**Réponse JSON :**")
                st.json(result)
            
            with col_res2:
                st.markdown("**Résumé :**")
                st.metric(
                    label="Espèce prédite",
                    value=result['prediction'].upper(),
                    delta=f"{result['confidence']*100:.1f}% confiance"
                )
                
                for species, prob in result['probabilities'].items():
                    st.progress(prob, text=f"{species}: {prob:.1%}")
        else:
            st.error("❌ Erreur lors de la requête")
            st.json(result)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d;">
    <p>TP Classification des Iris - Apprentissage Automatique</p>
    <p>Stack : Flask + Streamlit + Scikit-learn + Plotly</p>
</div>
""", unsafe_allow_html=True)