import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
from datetime import datetime
import json

# Correction du chemin d'importation
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Import the AIModule class with error handling
try:
    from ai_module import AIModule
except ImportError as e:
    st.error(f"Erreur d'importation du module AI: {e}")
    st.stop()

# Initialize the AI Module
@st.cache_resource
def load_ai_module():
    try:
        # Utiliser le chemin relatif
        data_dir = './extracted_data'
        ai_module = AIModule(data_dir=data_dir)
        success = ai_module.load_data()
        if success:
            return ai_module
        else:
            st.error("Erreur lors du chargement des données dans le module IA.")
            return None
    except Exception as e:
        st.error(f"Erreur lors du chargement du module IA: {e}")
        return None

# Load indicator names from CSV file with better error handling
@st.cache_data
def load_indicator_names():
    try:
        # Le fichier indicateurs.csv se trouve dans extracted_data/
        indicators_file_path = './extracted_data/indicateurs.csv'
        
        if os.path.exists(indicators_file_path):
            indicators_df = pd.read_csv(indicators_file_path, encoding='utf-8', engine='python', on_bad_lines='skip')
            st.success("Fichier indicateurs.csv chargé avec succès depuis extracted_data/")
            
            # Vérifier la structure du fichier
            if 'id' in indicators_df.columns and 'nom' in indicators_df.columns:
                return {int(row['id']): row['nom'] for _, row in indicators_df.iterrows()}
            else:
                st.warning("Colonnes 'id' ou 'nom' manquantes dans indicateurs.csv")
                return {}
        else:
            st.warning("Fichier indicateurs.csv non trouvé dans le dossier 'extracted_data'. Vérifiez le chemin.")
            return {}
            
    except Exception as e:
        st.error(f"Erreur lors du chargement des indicateurs: {e}")
        return {}

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        margin-bottom: 20px;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #0D47A1;
        margin-top: 30px;
        margin-bottom: 15px;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 15px;
        border-radius: 5px;
        margin-bottom: 20px;
    }
    .warning-box {
        background-color: #FFF9C4;
        padding: 15px;
        border-radius: 5px;
        margin-bottom: 20px;
    }
    .stProgress .st-bo {
        background-color: #1E88E5;
    }
    /* Hide the default sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }
    /* Navigation menu styling */
    .horizontal-menu {
        display: flex;
        justify-content: space-around;
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 20px;
        flex-wrap: wrap;
    }
    .menu-item {
        padding: 8px 16px;
        text-decoration: none;
        color: #0D47A1;
        border-radius: 5px;
        font-weight: 500;
        cursor: pointer;
    }
    .menu-item:hover {
        background-color: #E3F2FD;
    }
    .menu-item-active {
        background-color: #1E88E5;
        color: white;
    }
    /* Custom success message that's less intrusive */
    .quiet-success {
        color: #4CAF50;
        font-size: 0.8rem;
        margin-top: -15px;
        margin-bottom: 10px;
        text-align: right;
    }
    /* Style for nav buttons */
    div[data-testid="stHorizontalBlock"] button {
        background-color: #f0f2f6;
        color: #0D47A1;
        border: none;
        border-radius: 5px;
        font-weight: 500;
    }
    div[data-testid="stHorizontalBlock"] button:hover {
        background-color: #E3F2FD;
    }
    button[data-testid="baseButton-secondary"] {
        background-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">Interface de Test du Module IA</h1>', unsafe_allow_html=True)

# Load AI module with error handling
ai_module = load_ai_module()
if ai_module is None:
    st.error("Impossible de charger le module IA. Vérifiez que les fichiers de données sont présents dans le dossier 'extracted_data'.")
    st.stop()

# Load indicator names
INDICATOR_NAMES = load_indicator_names()

# Vérifier la structure des données
if not hasattr(ai_module, 'data') or ai_module.data is None:
    st.error("Aucune donnée chargée dans le module IA.")
    st.stop()

# Afficher les clés disponibles pour le débogage
st.sidebar.markdown("### Debug Info")
st.sidebar.write("Clés des données:", list(ai_module.data.keys()))

# Define navigation pages
pages = ["Accueil", "Prédiction des Indicateurs", "Clustering des Communes", "À propos"]

# Create horizontal navigation menu
if 'page' not in st.session_state:
    st.session_state.page = "Accueil"

# Create buttons for navigation
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("Accueil", use_container_width=True):
        st.session_state.page = "Accueil"
with col2:
    if st.button("Prédiction des Indicateurs", use_container_width=True):
        st.session_state.page = "Prédiction des Indicateurs"
with col3:
    if st.button("Clustering des Communes", use_container_width=True):
        st.session_state.page = "Clustering des Communes"
with col4:
    if st.button("À propos", use_container_width=True):
        st.session_state.page = "À propos"

# Display content based on page selection
if st.session_state.page == "Accueil":
    st.markdown('<h2 class="sub-header">Tableau de bord IA pour la digitalisation communale</h2>', unsafe_allow_html=True)
    
    # Vérifier que les données communes existent
    if 'communes' not in ai_module.data:
        st.error("Données des communes non disponibles dans la structure de données.")
    else:
        # Add a quick statistics section with more visual appeal
        st.markdown('<div style="background-color:#EEF7FA; padding:20px; border-radius:10px; margin-bottom:20px;">', unsafe_allow_html=True)
        st.markdown('<h3 style="color:#0D47A1;">Aperçu du système</h3>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            communes_count = len(ai_module.data['communes']) if 'communes' in ai_module.data else 0
            st.markdown(f'''
            <div style="background-color:white; padding:15px; border-radius:5px; text-align:center; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
                <h1 style="color:#1E88E5; font-size:2.5rem; margin:0;">{communes_count}</h1>
                <p style="font-size:1rem; margin:5px 0 0 0;">Communes</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            if 'donnees' in ai_module.data and not ai_module.data['donnees'].empty:
                indicators_count = len(ai_module.data['donnees']['indicateur_id'].unique())
            else:
                indicators_count = 0
            st.markdown(f'''
            <div style="background-color:white; padding:15px; border-radius:5px; text-align:center; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
                <h1 style="color:#1E88E5; font-size:2.5rem; margin:0;">{indicators_count}</h1>
                <p style="font-size:1rem; margin:5px 0 0 0;">Indicateurs</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col3:
            if 'donnees' in ai_module.data and not ai_module.data['donnees'].empty:
                years = sorted(ai_module.data['donnees']['year'].unique())
                period = f"{min(years)} - {max(years)}" if years else "N/A"
                years_count = len(years)
            else:
                years_count = 0
                period = "N/A"
            st.markdown(f'''
            <div style="background-color:white; padding:15px; border-radius:5px; text-align:center; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
                <h1 style="color:#1E88E5; font-size:2.5rem; margin:0;">{years_count}</h1>
                <p style="font-size:1rem; margin:5px 0 0 0;">Années ({period})</p>
            </div>
            ''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Add dashboard with key indicators
    st.markdown('<h3 class="sub-header">Tableau de bord analytique</h3>', unsafe_allow_html=True)
    
    # Create dashboard tabs
    dashboard_tabs = st.tabs(["Tendances générales", "Analyse comparative", "Aperçu des données"])
    
    with dashboard_tabs[0]:
        st.markdown("### Tendances des indicateurs clés")
        
        # Vérifier que nous avons des données
        if 'communes' not in ai_module.data or 'donnees' not in ai_module.data:
            st.warning("Données insuffisantes pour afficher les tendances.")
        else:
            # Get sample of communes for overview
            sample_communes = list(ai_module.data['communes']['id'].head(5))
            
            # Choose key indicators to display
            key_indicators = [1, 3, 4, 7]  # Adjust based on actual important indicators
            
            # Get historical data for these indicators and communes
            hist_data = ai_module.data['donnees']
            hist_data = hist_data[hist_data['commune_id'].isin(sample_communes)]
            hist_data = hist_data[hist_data['indicateur_id'].isin(key_indicators)]
            
            if not hist_data.empty:
                # Create aggregated data by year and indicator
                agg_data = hist_data.groupby(['year', 'indicateur_id'])['valeur'].mean().reset_index()
                
                # Plot trends
                fig = px.line(
                    agg_data, 
                    x='year', 
                    y='valeur', 
                    color='indicateur_id',
                    color_discrete_sequence=px.colors.qualitative.Bold,
                    markers=True,
                    labels={"year": "Année", "valeur": "Valeur moyenne", "indicateur_id": "Indicateur"},
                    title="Évolution des indicateurs clés au fil du temps"
                )
                
                # Map indicator IDs to names
                fig.for_each_trace(lambda t: t.update(name=INDICATOR_NAMES.get(int(t.name), f"Indicateur {t.name}")))
                
                fig.update_layout(
                    legend_title="Indicateur",
                    hovermode="x unified",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Aucune donnée disponible pour les indicateurs sélectionnés.")
        
    with dashboard_tabs[1]:
        st.markdown("### Comparaison des communes")
        
        # Create a sample clustering preview
        with st.spinner('Génération des aperçus de clustering...'):
            try:
                # Get a quick clustering
                clusters = ai_module.cluster_communes(n_clusters=3)
                
                # Convert to DataFrames for easier plotting
                pca_df = pd.DataFrame(
                    clusters['commune_coords_pca'], 
                    columns=[f'PC{i+1}' for i in range(len(clusters['commune_coords_pca'][0]))]
                )
                pca_df['commune_id'] = clusters['commune_ids']
                pca_df['cluster'] = clusters['cluster_labels']
                pca_df['cluster'] = pca_df['cluster'].astype(str)
                
                # Map commune IDs to names
                commune_names = dict(zip(ai_module.data['communes']['id'], ai_module.data['communes']['nom']))
                pca_df['commune_name'] = pca_df['commune_id'].map(commune_names)
                
                # Create scatter plot with the first 2 components
                fig_pca = px.scatter(
                    pca_df,
                    x='PC1',
                    y='PC2',
                    color='cluster',
                    hover_name='commune_name',
                    title="Aperçu du clustering des communes",
                    labels={'cluster': 'Groupe'},
                    color_discrete_sequence=px.colors.qualitative.Bold,
                    height=500
                )
                
                # Add cluster centers
                centers_df = pd.DataFrame(
                    clusters['cluster_centers_pca'],
                    columns=[f'PC{i+1}' for i in range(len(clusters['cluster_centers_pca'][0]))]
                )
                centers_df['cluster'] = [str(i) for i in range(len(centers_df))]
                
                fig_pca.add_trace(
                    go.Scatter(
                        x=centers_df['PC1'],
                        y=centers_df['PC2'],
                        mode='markers',
                        marker=dict(
                            symbol='star',
                            size=15,
                            color='black',
                            line=dict(width=2)
                        ),
                        name='Centres des groupes'
                    )
                )
                
                st.plotly_chart(fig_pca, use_container_width=True)
                
                # Add a note about clustering
                st.info("Cette visualisation montre comment les communes sont regroupées selon leurs profils de digitalisation. Utilisez l'onglet 'Clustering des Communes' pour une analyse plus détaillée.")
            except Exception as e:
                st.error(f"Erreur lors du clustering: {e}")
    
    with dashboard_tabs[2]:
        st.markdown("### Aperçu des données")
        
        # Show sample of data in tabs
        data_tabs = st.tabs(["Communes", "Indicateurs", "Données brutes"])
        
        with data_tabs[0]:
            if 'communes' in ai_module.data:
                st.dataframe(ai_module.data['communes'])
            else:
                st.warning("Données des communes non disponibles")
            
        with data_tabs[1]:
            # Charger les indicateurs depuis le fichier dans extracted_data
            try:
                indicators_file_path = './extracted_data/indicateurs.csv'
                if os.path.exists(indicators_file_path):
                    indicators_df = pd.read_csv(indicators_file_path, 
                                              encoding='utf-8', 
                                              engine='python', 
                                              on_bad_lines='skip')
                    # Afficher seulement les colonnes pertinentes
                    display_columns = ['id', 'nom']
                    if 'description' in indicators_df.columns:
                        display_columns.append('description')
                    if 'domaine_id' in indicators_df.columns:
                        display_columns.append('domaine_id')
                        
                    st.dataframe(indicators_df[display_columns])
                else:
                    st.warning("Fichier indicateurs.csv non trouvé dans extracted_data/")
                    # Fallback vers le mapping chargé
                    if INDICATOR_NAMES:
                        indicators_df = pd.DataFrame([
                            {"id": ind_id, "nom": name} 
                            for ind_id, name in INDICATOR_NAMES.items()
                        ])
                        st.dataframe(indicators_df)
            except Exception as e:
                st.error(f"Erreur lors du chargement du fichier indicateurs.csv: {e}")
                # Fallback vers le mapping chargé
                if INDICATOR_NAMES:
                    indicators_df = pd.DataFrame([
                        {"id": ind_id, "nom": name} 
                        for ind_id, name in INDICATOR_NAMES.items()
                    ])
                    st.dataframe(indicators_df)
            
        with data_tabs[2]:
            if 'donnees' in ai_module.data:
                st.dataframe(ai_module.data['donnees'].head(100))
            else:
                st.warning("Données brutes non disponibles")
    
    # Guide section
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("""
    ## Comment utiliser ce module IA

    Cette interface vous permet d'utiliser les fonctionnalités d'intelligence artificielle pour analyser la digitalisation des communes:

    1. **Prédiction des Indicateurs**: Obtenez des prévisions pour les années futures basées sur les tendances historiques
    2. **Clustering des Communes**: Découvrez comment les communes sont regroupées selon leur profil de digitalisation

    Utilisez le menu de navigation en haut de la page pour accéder aux différentes fonctionnalités.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

elif st.session_state.page == "Prédiction des Indicateurs":
    st.markdown('<h2 class="sub-header">Prédiction des Indicateurs</h2>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("""
    Cette section vous permet de tester l'algorithme de prédiction qui utilise des modèles de régression linéaire pour estimer les valeurs futures des indicateurs.
    
    Sélectionnez les communes, les indicateurs et le nombre d'années à prédire, puis visualisez les résultats sous forme de graphiques.
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Vérifier que nous avons des données
    if 'communes' not in ai_module.data or 'donnees' not in ai_module.data:
        st.error("Données insuffisantes pour effectuer des prédictions.")
    else:
        # Create input form for predictions
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                # Get all commune options
                commune_options = {row['id']: row['nom'] for _, row in ai_module.data['communes'].iterrows()}
                selected_communes = st.multiselect(
                    "Sélectionnez les communes",
                    options=list(commune_options.keys()),
                    format_func=lambda x: commune_options[x],
                    default=[list(commune_options.keys())[0]] if commune_options else []
                )
            
            with col2:
                # Get all indicator options
                indicator_options = {ind: INDICATOR_NAMES.get(ind, f"Indicateur {ind}") 
                                  for ind in ai_module.data['donnees']['indicateur_id'].unique()}
                selected_indicators = st.multiselect(
                    "Sélectionnez les indicateurs",
                    options=list(indicator_options.keys()),
                    format_func=lambda x: indicator_options[x],
                    default=[1, 2] if indicator_options else []
                )
            
            col1, col2 = st.columns(2)
            
            with col1:
                prediction_method = st.radio(
                    "Méthode de prédiction",
                    ["Nombre d'années à prédire", "Année cible spécifique"],
                    horizontal=True
                )
            
            with col2:
                # Get the latest year from the data to set appropriate defaults
                latest_year = int(ai_module.data['donnees']['year'].max()) if not ai_module.data['donnees'].empty else 2021
                
                if prediction_method == "Nombre d'années à prédire":
                    years_to_predict = st.slider("Nombre d'années à prédire", 1, 10, 2)
                    target_year = latest_year + years_to_predict
                    st.info(f"Prédiction jusqu'à l'année {target_year}")
                else:
                    min_year = latest_year + 1
                    target_year = st.number_input("Année cible de prédiction", 
                                                min_value=min_year, 
                                                max_value=min_year + 20, 
                                                value=min_year + 3)
                    years_to_predict = target_year - latest_year
                    st.info(f"Prédiction sur {years_to_predict} années")
            
            submit_prediction = st.form_submit_button("Générer les prédictions")
        
        # Process prediction when button is clicked
        if submit_prediction:
            if not selected_communes:
                st.error("Veuillez sélectionner au moins une commune.")
            elif not selected_indicators:
                st.error("Veuillez sélectionner au moins un indicateur.")
            else:
                with st.spinner('Génération des prédictions en cours...'):
                    try:
                        # Get predictions
                        predictions = ai_module.predict_indicators(
                            years_to_predict=years_to_predict,
                            communes=selected_communes
                        )
                        
                        # Filter by selected indicators
                        predictions = predictions[predictions['indicateur_id'].isin(selected_indicators)]
                        
                        # Get historical data
                        historical_data = ai_module.data['donnees']
                        historical_data = historical_data[historical_data['commune_id'].isin(selected_communes)]
                        historical_data = historical_data[historical_data['indicateur_id'].isin(selected_indicators)]
                        
                        # Convert to common format
                        historical_df = historical_data[['commune_id', 'indicateur_id', 'year', 'valeur']].rename(
                            columns={'valeur': 'predicted_value'}
                        ).assign(is_prediction=False)
                        
                        # Combine data
                        combined_data = pd.concat([historical_df, predictions])
                        
                        # Display results
                        st.markdown('<h3 class="sub-header">Résultats des prédictions</h3>', unsafe_allow_html=True)
                        
                        # Create tabs for different visualization options
                        viz_tab1, viz_tab2 = st.tabs(["Graphiques par commune", "Graphiques par indicateur"])
                        
                        with viz_tab1:
                            for commune_id in selected_communes:
                                commune_name = commune_options[commune_id]
                                st.subheader(f"Commune: {commune_name}")
                                
                                # Filter data for this commune
                                commune_data = combined_data[combined_data['commune_id'] == commune_id]
                                
                                # Create one plot per indicator
                                for indicator_id in selected_indicators:
                                    indicator_name = indicator_options[indicator_id]
                                    indicator_data = commune_data[commune_data['indicateur_id'] == indicator_id]
                                    
                                    if not indicator_data.empty:
                                        # Sort by year
                                        indicator_data = indicator_data.sort_values('year')
                                        
                                        # Split data into historical and predictions
                                        historical = indicator_data[~indicator_data['is_prediction']]
                                        predictions = indicator_data[indicator_data['is_prediction']]
                                        
                                        # Create figure with go.Figure for more control
                                        fig = go.Figure()
                                        
                                        # Add historical data trace
                                        fig.add_trace(go.Scatter(
                                            x=historical['year'],
                                            y=historical['predicted_value'],
                                            mode='lines+markers',
                                            name='Données historiques',
                                            line=dict(color='#1E88E5', width=2),
                                            marker=dict(size=8, color='#1E88E5')
                                        ))
                                        
                                        # Add prediction trace with confidence interval
                                        if not predictions.empty:
                                            # Add the prediction line
                                            fig.add_trace(go.Scatter(
                                                x=predictions['year'],
                                                y=predictions['predicted_value'],
                                                mode='lines+markers',
                                                name='Prédictions',
                                                line=dict(color='#FFC107', width=2),
                                                marker=dict(size=8, color='#FFC107')
                                            ))
                                            
                                            # Create confidence interval (±10% of predicted value)
                                            upper_bound = predictions['predicted_value'] * 1.1
                                            lower_bound = predictions['predicted_value'] * 0.9
                                            
                                            # Add confidence interval as a filled area
                                            fig.add_trace(go.Scatter(
                                                x=predictions['year'].tolist() + predictions['year'].tolist()[::-1],
                                                y=upper_bound.tolist() + lower_bound.tolist()[::-1],
                                                fill='toself',
                                                fillcolor='rgba(255, 193, 7, 0.2)',
                                                line=dict(color='rgba(255, 193, 7, 0)'),
                                                hoverinfo='skip',
                                                showlegend=True,
                                                name='Intervalle de confiance (±10%)'
                                            ))
                                        
                                        # Add a target year marker if using specific year prediction
                                        if prediction_method == "Année cible spécifique":
                                            target_year_value = predictions[predictions['year'] == target_year]['predicted_value'].values
                                            if len(target_year_value) > 0:
                                                fig.add_trace(go.Scatter(
                                                    x=[target_year],
                                                    y=[target_year_value[0]],
                                                    mode='markers',
                                                    marker=dict(
                                                        symbol='star',
                                                        size=15,
                                                        color='#FF5252',
                                                        line=dict(width=2, color='#FF5252')
                                                    ),
                                                    name=f'Cible: {target_year}'
                                                ))
                                        
                                        # Update layout
                                        fig.update_layout(
                                            title=f"{indicator_name}",
                                            xaxis_title="Année",
                                            yaxis_title="Valeur",
                                            legend_title="Type",
                                            hovermode="x unified",
                                            legend=dict(
                                                orientation="h",
                                                yanchor="bottom",
                                                y=1.02,
                                                xanchor="right",
                                                x=1
                                            )
                                        )
                                            
                                        st.plotly_chart(fig, use_container_width=True)
                        
                        with viz_tab2:
                            for indicator_id in selected_indicators:
                                indicator_name = indicator_options[indicator_id]
                                st.subheader(f"Indicateur: {indicator_name}")
                                
                                # Filter data for this indicator
                                indicator_data = combined_data[combined_data['indicateur_id'] == indicator_id]
                                
                                # Create a figure with all communes
                                if not indicator_data.empty:
                                    # Convert commune_id to commune_name for better readability
                                    indicator_data['commune_name'] = indicator_data['commune_id'].map(commune_options)
                                    
                                    # Create plotly figure
                                    fig = px.line(
                                        indicator_data,
                                        x='year',
                                        y='predicted_value',
                                        color='commune_name',
                                        line_dash='is_prediction',  # Use dash pattern for predictions
                                        markers=True,
                                        title=f"{indicator_name} - Toutes les communes"
                                    )
                                    
                                    fig.update_layout(
                                        xaxis_title="Année",
                                        yaxis_title="Valeur",
                                        legend_title="Commune"
                                    )
                                    
                                    # Update dash labels
                                    fig.update_layout(
                                        legend={
                                            'title': 'Communes et Type de données',
                                            'orientation': 'h',
                                            'yanchor': 'bottom',
                                            'y': 1.02,
                                            'xanchor': 'right',
                                            'x': 1
                                        }
                                    )
                                    
                                    st.plotly_chart(fig, use_container_width=True)
                        
                        # Show data in table form
                        with st.expander("Afficher les données en format tableau"):
                            display_df = combined_data.copy()
                            display_df['commune_name'] = display_df['commune_id'].map(commune_options)
                            display_df['indicator_name'] = display_df['indicateur_id'].map(indicator_options)
                            display_df['type'] = display_df['is_prediction'].map({True: "Prédiction", False: "Historique"})
                            display_df = display_df[['commune_name', 'indicator_name', 'year', 'predicted_value', 'type']]
                            display_df.columns = ['Commune', 'Indicateur', 'Année', 'Valeur', 'Type']
                            st.dataframe(display_df)
                    
                    except Exception as e:
                        st.error(f"Erreur lors de la prédiction: {e}")

elif st.session_state.page == "Clustering des Communes":
    st.markdown('<h2 class="sub-header">Clustering des Communes</h2>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("""
    Cette section vous permet de tester l'algorithme de clustering qui regroupe les communes selon leurs profils de digitalisation.
    
    Vous pouvez spécifier le nombre de clusters souhaité ou laisser l'algorithme déterminer automatiquement le nombre optimal.
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Vérifier que nous avons des données pour le clustering
    if 'communes' not in ai_module.data or 'donnees' not in ai_module.data:
        st.error("Données insuffisantes pour effectuer le clustering.")
    else:
        # Create input form for clustering
        with st.form("clustering_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                use_auto_clusters = st.checkbox("Déterminer automatiquement le nombre de clusters", value=True)
                n_clusters = None
                if not use_auto_clusters:
                    n_clusters = st.slider("Nombre de clusters", 2, 10, 4)
            
            with col2:
                max_clusters = st.slider("Nombre maximum de clusters à essayer", 3, 15, 10)
            
            submit_clustering = st.form_submit_button("Exécuter le clustering")
        
        # Process clustering when button is clicked
        if submit_clustering:
            with st.spinner('Exécution du clustering en cours...'):
                try:
                    # Perform clustering
                    # Pass n_clusters as None when auto detection is enabled, otherwise pass the selected value
                    selected_n_clusters = None if use_auto_clusters else n_clusters
                    clusters = ai_module.cluster_communes(n_clusters=selected_n_clusters, max_clusters=max_clusters)
                    
                    # Output debug message to verify what value was actually used
                    if use_auto_clusters:
                        st.info(f"Mode automatique activé: Le système a déterminé {clusters['n_clusters']} clusters comme optimal.")
                    else:
                        st.info(f"Mode manuel activé: {n_clusters} clusters ont été utilisés comme demandé.")
                    
                    # Get cluster characteristics
                    characteristics = ai_module.get_cluster_characteristics()
                    
                    # Display results
                    st.markdown('<h3 class="sub-header">Résultats du Clustering</h3>', unsafe_allow_html=True)
                    
                    # Information about number of clusters
                    st.success(f"Les communes ont été regroupées en {clusters['n_clusters']} clusters.")
                    
                    # Display cluster stats
                    st.subheader("Statistiques des clusters")
                    
                    # Create a DataFrame with cluster counts
                    cluster_counts = pd.DataFrame({
                        'Cluster': list(characteristics['commune_counts'].keys()),
                        'Nombre de communes': list(characteristics['commune_counts'].values())
                    })
                    
                    # Plot cluster counts
                    fig_counts = px.bar(
                        cluster_counts,
                        x='Cluster',
                        y='Nombre de communes',
                        title="Nombre de communes par cluster",
                        color='Cluster',
                        text='Nombre de communes'
                    )
                    
                    fig_counts.update_layout(xaxis_title="Cluster", yaxis_title="Nombre de communes")
                    st.plotly_chart(fig_counts, use_container_width=True)
                    
                    # Create tabs for different visualizations
                    viz_tab1, viz_tab2, viz_tab3 = st.tabs(["Vue PCA", "Caractéristiques des clusters", "Communes par cluster"])
                    
                    with viz_tab1:
                        st.subheader("Visualisation des clusters (Analyse en Composantes Principales)")
                        
                        # Convert to DataFrames for easier plotting
                        pca_df = pd.DataFrame(
                            clusters['commune_coords_pca'], 
                            columns=[f'PC{i+1}' for i in range(len(clusters['commune_coords_pca'][0]))]
                        )
                        pca_df['commune_id'] = clusters['commune_ids']
                        pca_df['cluster'] = clusters['cluster_labels']
                        pca_df['cluster'] = pca_df['cluster'].astype(str)
                        
                        # Map commune IDs to names
                        commune_names = dict(zip(ai_module.data['communes']['id'], ai_module.data['communes']['nom']))
                        pca_df['commune_name'] = pca_df['commune_id'].map(commune_names)
                        
                        # Create PCA scatter plot with the first 2 components
                        fig_pca = px.scatter(
                            pca_df,
                            x='PC1',
                            y='PC2',
                            color='cluster',
                            hover_name='commune_name',
                            hover_data=['commune_id'],
                            title="Visualisation des clusters (PCA)",
                            labels={'cluster': 'Cluster'}
                        )
                        
                        # Add cluster centers
                        centers_df = pd.DataFrame(
                            clusters['cluster_centers_pca'],
                            columns=[f'PC{i+1}' for i in range(len(clusters['cluster_centers_pca'][0]))]
                        )
                        centers_df['cluster'] = [str(i) for i in range(len(centers_df))]
                        
                        fig_pca.add_trace(
                            go.Scatter(
                                x=centers_df['PC1'],
                                y=centers_df['PC2'],
                                mode='markers',
                                marker=dict(
                                    symbol='x',
                                    size=12,
                                    color='black',
                                    line=dict(width=2)
                                ),
                                name='Centres des clusters'
                            )
                        )
                        
                        st.plotly_chart(fig_pca, use_container_width=True)
                        
                        # Show explained variance
                        variance_df = pd.DataFrame({
                            'Composante': [f'PC{i+1}' for i in range(len(clusters['pca_explained_variance']))],
                            'Variance expliquée (%)': [v * 100 for v in clusters['pca_explained_variance']]
                        })
                        
                        fig_var = px.bar(
                            variance_df,
                            x='Composante',
                            y='Variance expliquée (%)',
                            title="Variance expliquée par composante principale"
                        )
                        
                        st.plotly_chart(fig_var, use_container_width=True)
                        
                    with viz_tab2:
                        st.subheader("Caractéristiques des clusters")
                        
                        # For each cluster, show distinctive indicators
                        for cluster_id, data in characteristics['distinctive_indicators'].items():
                            with st.expander(f"Cluster {cluster_id} - Caractéristiques principales"):
                                # Create a DataFrame for the top indicators
                                top_indicators = []
                                for ind_id in data['top_indicators']:
                                    top_indicators.append({
                                        'Indicateur': INDICATOR_NAMES.get(ind_id, f"Indicateur {ind_id}"),
                                        'Valeur moyenne': data['mean_values'][ind_id]
                                    })
                                
                                top_df = pd.DataFrame(top_indicators)
                                
                                # Plot as bar chart
                                fig_top = px.bar(
                                    top_df,
                                    x='Indicateur',
                                    y='Valeur moyenne',
                                    title=f"Indicateurs distinctifs du Cluster {cluster_id}",
                                    text='Valeur moyenne'
                                )
                                
                                fig_top.update_layout(
                                    xaxis_title="Indicateur",
                                    yaxis_title="Valeur moyenne"
                                )
                                
                                # Rotate x-axis labels for readability
                                fig_top.update_layout(xaxis=dict(tickangle=45))
                                
                                st.plotly_chart(fig_top, use_container_width=True)
                                
                                # Show data in table
                                st.dataframe(top_df)
                        
                        # Show radar chart comparing all clusters
                        st.subheader("Comparaison des clusters (Radar Chart)")
                        
                        # Get cluster means for all indicators
                        cluster_means = characteristics['cluster_means']
                        
                        # Prepare data for radar chart
                        radar_data = []
                        
                        # Get all indicators across all clusters
                        all_indicators = set()
                        for cluster_data in cluster_means.values():
                            all_indicators.update(cluster_data.keys())
                        all_indicators = sorted(list(all_indicators))
                        
                        # Create figure
                        fig_radar = go.Figure()
                        
                        # Add each cluster as a trace
                        for cluster_id, means in cluster_means.items():
                            values = [means.get(ind, 0) for ind in all_indicators]
                            
                            fig_radar.add_trace(go.Scatterpolar(
                                r=values,
                                theta=[INDICATOR_NAMES.get(int(ind), f"Ind {ind}") for ind in all_indicators],
                                fill='toself',
                                name=f'Cluster {cluster_id}'
                            ))
                        
                        fig_radar.update_layout(
                            polar=dict(
                                radialaxis=dict(
                                    visible=True
                                )
                            ),
                            title="Profils des clusters (tous les indicateurs)"
                        )
                        
                        st.plotly_chart(fig_radar, use_container_width=True)
                        
                    with viz_tab3:
                        st.subheader("Communes par cluster")
                        
                        # Create a DataFrame with commune info and their assigned clusters
                        communes_df = pd.DataFrame({
                            'commune_id': clusters['commune_ids'],
                            'cluster': clusters['cluster_labels']
                        })
                        
                        # Get commune names from original data
                        commune_info = ai_module.data['communes'][['id', 'nom', 'departement_id']]
                        communes_df = pd.merge(communes_df, commune_info, left_on='commune_id', right_on='id')
                        communes_df = communes_df[['nom', 'departement_id', 'cluster']]
                        communes_df.columns = ['Commune', 'Département', 'Cluster']
                        
                        # Create tabs for different visualizations
                        commune_tabs = st.tabs(["Carte géographique", "Liste des communes", "Statistiques par département"])
                        
                        with commune_tabs[0]:
                            st.markdown("### Visualisation géographique des clusters")
                            
                            # Synthetic coordinate generation for demonstration
                            # In a real application, you would use actual coordinates from a GeoJSON file or database
                            # This is just for visualization purposes
                            
                            # Get unique departments
                            departments = ai_module.data['departements']['id'].unique()
                            dept_count = len(departments)
                            
                            # Create synthetic base coordinates for each department (grid layout)
                            dept_coords = {}
                            grid_size = int(np.ceil(np.sqrt(dept_count)))
                            
                            for i, dept_id in enumerate(departments):
                                row = i // grid_size
                                col = i % grid_size
                                # Base coordinates for department (synthetic)
                                base_lat = 46.0 + (row * 0.5)  # Starting at roughly center of France
                                base_lon = 1.0 + (col * 0.8)
                                dept_coords[dept_id] = (base_lat, base_lon)
                            
                            # Add synthetic coordinates for each commune based on its department
                            # For visualization purposes only
                            communes_with_coords = communes_df.copy()
                            communes_with_coords['latitude'] = 0.0
                            communes_with_coords['longitude'] = 0.0
                            
                            for i, row in communes_with_coords.iterrows():
                                dept_id = row['Département']
                                if dept_id in dept_coords:
                                    base_lat, base_lon = dept_coords[dept_id]
                                    # Add small random offset for each commune in the department
                                    communes_with_coords.at[i, 'latitude'] = base_lat + (np.random.random() - 0.5) * 0.3
                                    communes_with_coords.at[i, 'longitude'] = base_lon + (np.random.random() - 0.5) * 0.3
                            
                            # Create color map
                            colors = px.colors.qualitative.Bold
                            color_map = {str(i): colors[i % len(colors)] for i in range(clusters['n_clusters'])}
                            
                            # Create a map visualization
                            fig_map = px.scatter_mapbox(
                                communes_with_coords,
                                lat='latitude',
                                lon='longitude',
                                color='Cluster',
                                hover_name='Commune',
                                zoom=5,
                                color_discrete_map=color_map,
                                size_max=15,
                                height=600,
                                title="Distribution géographique des clusters"
                            )
                            
                            fig_map.update_layout(
                                mapbox_style="open-street-map",
                                margin={"r": 0, "t": 40, "l": 0, "b": 0}
                            )
                            
                            st.plotly_chart(fig_map, use_container_width=True)
                            
                            st.info("Note: Cette carte utilise des coordonnées synthétiques pour la démonstration. Dans une implémentation complète, des coordonnées géographiques réelles seraient utilisées.")
                        
                        with commune_tabs[1]:
                            st.markdown("### Liste des communes par cluster")
                            
                            # Allow filtering by cluster
                            selected_cluster = st.selectbox(
                                "Filtrer par cluster",
                                options=['Tous'] + [str(i) for i in range(clusters['n_clusters'])],
                            )
                            
                            if selected_cluster != 'Tous':
                                filtered_df = communes_df[communes_df['Cluster'] == int(selected_cluster)]
                            else:
                                filtered_df = communes_df
                            
                            # Sort by cluster and then by commune name
                            filtered_df = filtered_df.sort_values(['Cluster', 'Commune'])
                            
                            # Show table of communes
                            st.dataframe(filtered_df, use_container_width=True)
                            
                            # Add export button
                            csv = filtered_df.to_csv(index=False)
                            st.download_button(
                                label="Exporter en CSV",
                                data=csv,
                                file_name=f"communes_clusters{'_'+selected_cluster if selected_cluster != 'Tous' else ''}.csv",
                                mime="text/csv"
                            )
                        
                        with commune_tabs[2]:
                            st.markdown("### Statistiques par département")
                            
                            # Get department names
                            dept_info = ai_module.data['departements']
                            dept_names = dict(zip(dept_info['id'], dept_info['nom']))
                            
                            # Add department name
                            communes_df['Département_Nom'] = communes_df['Département'].map(dept_names)
                            
                            # Create count table
                            dept_cluster_count = pd.crosstab(
                                communes_df['Département_Nom'], 
                                communes_df['Cluster'],
                                margins=True, 
                                margins_name='Total'
                            )
                            
                            st.dataframe(dept_cluster_count, use_container_width=True)
                            
                            # Plot as stacked bar chart
                            dept_cluster_count_no_total = dept_cluster_count.iloc[:-1, :-1]
                            
                            # Create a more visually appealing chart
                            fig_dept = px.bar(
                                dept_cluster_count_no_total,
                                title="Distribution des clusters par département",
                                barmode='stack',
                                color_discrete_sequence=px.colors.qualitative.Bold
                            )
                            
                            fig_dept.update_layout(
                                xaxis_title="Département",
                                yaxis_title="Nombre de communes",
                                legend_title="Cluster",
                                height=500,
                                xaxis={'categoryorder':'total descending'}  # Sort by total
                            )
                            
                            st.plotly_chart(fig_dept, use_container_width=True)
                            
                            # Add a heatmap visualization
                            st.subheader("Heatmap de la distribution des clusters")
                            
                            # Normalize by row to see distribution
                            dept_pct = dept_cluster_count_no_total.div(dept_cluster_count_no_total.sum(axis=1), axis=0)
                            
                            fig_heat = px.imshow(
                                dept_pct.T,
                                text_auto='.0%',
                                aspect="auto",
                                color_continuous_scale=px.colors.sequential.Blues,
                                title="Proportion de chaque cluster par département"
                            )
                            
                            fig_heat.update_layout(
                                height=500,
                                xaxis_title="Département",
                                yaxis_title="Cluster"
                            )
                            
                            st.plotly_chart(fig_heat, use_container_width=True)
                
                except Exception as e:
                    st.error(f"Erreur lors du clustering: {e}")

elif st.session_state.page == "À propos":
    st.markdown('<h2 class="sub-header">À propos de cette application</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    Cette interface a été développée pour tester les fonctionnalités du module d'intelligence artificielle de la plateforme SID.
    
    ### Fonctionnalités principales
    
    - **Prédiction des indicateurs**: Utilise des modèles de régression linéaire pour prédire l'évolution future des indicateurs de digitalisation des communes.
    - **Clustering des communes**: Regroupe les communes selon leur profil de digitalisation en utilisant l'algorithme K-Means après une réduction de dimensionnalité par PCA.
    
    ### Données utilisées
    
    Les données utilisées proviennent de la base de données de la plateforme SID et comprennent:
    - Données sur les communes et les départements
    - Valeurs historiques des indicateurs de digitalisation
    
    ### Technologies
    
    - **Backend**: Python avec scikit-learn pour le machine learning
    - **Interface**: Streamlit
    - **Visualisation**: Plotly, Matplotlib
    
    ### Auteur
    
    Développé par l'équipe SID Platform en 2025.
    """)
    
    # Show runtime information
    st.markdown('<h3 class="sub-header">Informations techniques</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"Version de Python: {sys.version}")
        st.info(f"Version de Streamlit: {st.__version__}")
    
    with col2:
        st.info(f"Version de Pandas: {pd.__version__}")
        st.info(f"Version de Plotly: {plotly.__version__}")

# Footer
st.markdown("---")
st.markdown("© 2025 SID Platform | Interface de Test du Module IA")