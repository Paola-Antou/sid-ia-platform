
# SID Platform - Module IA pour la Digitalisation Communale

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

##  Description du Projet

Ce projet fait partie de la **Plateforme SID (Système d'Information Digital)** et propose un module d'intelligence artificielle dédié à l'analyse et à la prédiction des indicateurs de digitalisation des communes. L'application permet de visualiser les tendances historiques, prédire l'évolution future des indicateurs et regrouper les communes selon leurs profils de digitalisation.

##  Fonctionnalités

###  Module IA
- **Prédiction des indicateurs** : Utilisation de modèles de régression linéaire pour prédire l'évolution des indicateurs de digitalisation
- **Clustering des communes** : Regroupement automatique des communes selon leurs profils à l'aide de l'algorithme K-Means et PCA
- **Analyse comparative** : Visualisation des similarités et différences entre les communes

###  Tableaux de Bord Interactifs
- **Visualisations temporelles** : Graphiques interactifs montrant l'évolution des indicateurs
- **Cartes de clustering** : Représentation géographique des groupes de communes
- **Analyses comparatives** : Radar charts et heatmaps pour comparer les performances

###  Indicateurs Suivis
- Gouvernance locale (sessions de conseil, participation des élus)
- Gestion financière (exécution budgétaire, autofinancement)
- Transparence et redevabilité
- Planification du développement
- Coordination institutionnelle

## Installation

### Prérequis
- Python 3.8 ou supérieur
- pip (gestionnaire de packages Python)

### Étapes d'installation

1. **Cloner le repository**
   ```bash
   git clone https://github.com/votre-username/sid-ia-platform.git
   cd sid-ia-platform
   ```

2. **Créer un environnement virtuel (recommandé)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Sur Windows: venv\Scripts\activate
   ```

3. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```

4. **Structure des données**
   ```
   sid-ia-platform/
   ├── streamlit_app.py
   ├── ai_module.py
   ├── requirements.txt
   ├── README.md
   └── extracted_data/
       ├── annees.csv
       ├── communes.csv
       ├── departements.csv
       ├── domaines.csv
       ├── donnees.csv
       └── indicateurs.csv
   ```

5. **Lancer l'application**
   ```bash
   streamlit run streamlit_app.py
   ```

```
sid-ia-platform/
│
├── streamlit_app.py    # Application Streamlit principale
├── ai_module.py                 # Module IA avec algorithmes de ML
├── requirements.txt             # Dépendances Python
├── README.md                    # Documentation
│
└── extracted_data/              # Données de la plateforme SID
    ├── annees.csv              # Référentiel des années
    ├── communes.csv            # Liste des communes
    ├── departements.csv        # Liste des départements
    ├── domaines.csv            # Domaines des indicateurs
    ├── donnees.csv             # Données historiques des indicateurs
    └── indicateurs.csv         # Définition des indicateurs
```

##  Technologies Utilisées

### Backend & Machine Learning
- **Python** : Langage principal
- **Scikit-learn** : Algorithmes de machine learning (K-Means, PCA, Linear Regression)
- **Pandas** : Manipulation et analyse des données
- **NumPy** : Calculs scientifiques

### Interface Utilisateur
- **Streamlit** : Framework pour applications web interactives
- **Plotly** : Visualisations interactives et graphiques
- **CSS personnalisé** : Interface utilisateur améliorée

### Data Science
- **Clustering** : K-Means avec détermination automatique du nombre optimal de clusters
- **Réduction de dimension** : PCA (Analyse en Composantes Principales)
- **Prédiction** : Régression linéaire pour les séries temporelles
- **Métriques** : Score de silhouette pour l'évaluation des clusters

##  Algorithmes IA Implémentés

###  Prédiction des Indicateurs
```python
# Modèle de régression linéaire
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_future)
```

###  Clustering des Communes
```python
# Détermination automatique du nombre optimal de clusters
kmeans = KMeans(n_clusters=optimal_n, random_state=42)
clusters = kmeans.fit_predict(X_pca)
```

###  Analyse en Composantes Principales
```python
# Réduction de dimensionnalité
pca = PCA(n_components=10)
X_pca = pca.fit_transform(X_scaled)
```

## Utilisation de l'Application

### Page d'Accueil
- **Vue d'ensemble** : Statistiques générales du système
- **Tendances** : Évolution des indicateurs clés
- **Aperçu des données** : Exploration des jeux de données

### Prédiction des Indicateurs
1. Sélectionnez les communes et indicateurs d'intérêt
2. Choisissez la méthode de prédiction (nombre d'années ou année cible)
3. Visualisez les résultats sous forme de graphiques interactifs

### Clustering des Communes
1. Configurez les paramètres de clustering (automatique ou manuel)
2. Explorez les résultats via différentes visualisations
3. Analysez les caractéristiques de chaque cluster

##  Visualisations

- **Graphiques temporels** avec intervalles de confiance
- **Cartes PCA** des clusters de communes
- **Radar charts** comparatifs des indicateurs
- **Heatmaps** de distribution géographique
- **Graphiques en barres** des statistiques par cluster









