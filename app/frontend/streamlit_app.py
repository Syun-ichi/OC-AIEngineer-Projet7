"""
Interface Streamlit pour l'analyse de sentiment.
"""
import streamlit as st
import requests
import os
from typing import Optional

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Air Paradis - Analyse de Sentiment",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Air Paradis - Analyse de Sentiment")
st.markdown("Entrez un tweet pour analyser son sentiment.")


def call_api(text: str) -> Optional[dict]:
    """Appelle l'API de prédiction."""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": text},
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de l'appel à l'API: {e}")
        return None


def send_feedback(text: str, prediction: str, correct: bool):
    """Envoie le feedback à l'API."""
    try:
        response = requests.post(
            f"{API_URL}/feedback",
            json={
                "text": text,
                "prediction": prediction,
                "correct": correct
            },
            timeout=5
        )
        response.raise_for_status()
        return True
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de l'envoi du feedback: {e}")
        return False


# Interface
tweet_text = st.text_area(
    "Entrez le texte du tweet:",
    height=100,
    max_chars=500,
    placeholder="Exemple: I love flying with Air Paradis! Great service!"
)

if st.button("🔍 Analyser le sentiment", type="primary"):
    if not tweet_text.strip():
        st.warning("Veuillez entrer un texte.")
    else:
        with st.spinner("Analyse en cours..."):
            result = call_api(tweet_text)
        
        if result:
            sentiment = result["sentiment"]
            probability = result["probability"]
            model_version = result["model_version"]
            
            # Affichage du résultat
            col1, col2 = st.columns(2)
            
            with col1:
                if sentiment == "positive":
                    st.success(f"Sentiment: **{sentiment.upper()}** 😊")
                else:
                    st.error(f"Sentiment: **{sentiment.upper()}** 😞")
            
            with col2:
                st.info(f"Probabilité: **{probability:.2%}**")
            
            # Barre de progression
            st.progress(probability)
            
            # Version du modèle
            st.caption(f"Modèle: {model_version}")
            
            # Bouton de feedback
            st.markdown("---")
            st.markdown("### Feedback")
            st.markdown("La prédiction était-elle correcte?")
            
            col_fb1, col_fb2 = st.columns(2)
            
            with col_fb1:
                if st.button("✅ Correct", use_container_width=True):
                    send_feedback(tweet_text, sentiment, True)
                    st.success("Merci pour votre feedback!")
            
            with col_fb2:
                if st.button("❌ Incorrect", use_container_width=True):
                    send_feedback(tweet_text, sentiment, False)
                    st.info("Feedback enregistré. Merci!")

# Sidebar
with st.sidebar:
    st.header("ℹ️ Informations")
    st.markdown("""
    Cette application utilise un modèle de machine learning 
    pour analyser le sentiment des tweets.
    
    **Sentiment positif** 😊: Le tweet exprime un sentiment favorable
    
    **Sentiment négatif** 😞: Le tweet exprime un sentiment défavorable
    """)
    
    st.markdown("---")
    st.markdown(f"**API:** {API_URL}")

