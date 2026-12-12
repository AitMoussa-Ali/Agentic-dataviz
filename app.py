import json
import os
import re
from uuid import uuid4

import httpx
import streamlit as st

API_URL = os.getenv("CARBURANTS_API_URL", "http://127.0.0.1:8000").rstrip("/")
TOOL_LABELS = {
    "carburant_plus_disponible": "Chercher le carburant le plus disponible",
    "carburant_moins_disponible": "Chercher le carburant le moins disponible",
    "distribution_prix_par_ville": "Relever les prix par ville",
    "make_dashboard": "Préparer le tableau de bord des carburants",
    "carburants_plus_indisponibles": "Compter les indisponibilités par carburant",
}


def nouvelle_conversation():
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid4())


def afficher_reponse(resultat):
    st.markdown(resultat["reponse"])
    for chemin in resultat.get("visualisations", []):
        if re.fullmatch(r"/visualisations/[0-9a-f-]{36}", chemin):
            st.iframe(f"{API_URL}{chemin}", height=640, alt="Graphique interactif des carburants")


def interroger(question, progression):
    etapes = []
    erreur = False
    resultat = None
    try:
        with httpx.stream(
            "POST",
            f"{API_URL}/chat/stream",
            json={"question": question, "thread_id": st.session_state.thread_id},
            timeout=httpx.Timeout(240, connect=5),
        ) as flux:
            flux.raise_for_status()
            for ligne in flux.iter_lines():
                if not ligne:
                    continue
                evenement = json.loads(ligne)
                type_evenement = evenement["type"]
                nom = evenement.get("nom") or ""
                outil = TOOL_LABELS.get(nom, nom)
                if type_evenement == "agent":
                    texte = "Agent visualisation sélectionné" if nom == "visualisation" else "Agent analyse sélectionné"
                elif type_evenement == "outil_demarre":
                    texte = f"Appel MCP · {outil}"
                elif type_evenement == "outil_termine":
                    statut = "Échec" if evenement["statut"] == "error" else "Terminé"
                    texte = f"{statut} · {outil}"
                elif type_evenement == "rendu":
                    texte = "Génération du graphique HTML"
                elif type_evenement == "erreur":
                    erreur = True
                    continue
                elif type_evenement == "reponse":
                    resultat = evenement["resultat"]
                    break
                else:
                    continue
                etapes.append(texte)
                progression.write(texte)
    except httpx.ConnectError:
        resultat = {"reponse": "Le backend est inaccessible. Vérifie que FastAPI est lancé."}
        erreur = True
    except (httpx.HTTPError, ValueError, KeyError):
        resultat = {"reponse": "La réponse a été interrompue. Réessaie dans un instant."}
        erreur = True

    if resultat is None:
        resultat = {"reponse": "Le backend a fermé la connexion avant la réponse finale."}
        erreur = True
    progression.update(
        label="Exécution interrompue" if erreur else "Étapes d’exécution",
        state="error" if erreur else "complete",
        expanded=False,
    )
    return {**resultat, "etapes": etapes}


st.set_page_config(page_title="Assistant carburants", page_icon="⛽", layout="wide")
if "thread_id" not in st.session_state:
    nouvelle_conversation()

question_exemple = None
with st.sidebar:
    st.button("Nouvelle conversation", icon=":material/add:", on_click=nouvelle_conversation)
    st.caption("Le contexte est conservé pendant cette conversation.")
    if st.button("Générer le tableau de bord", width="stretch"):
        question_exemple = "Génère un tableau de bord des carburants."
    if st.button("Carburants les plus indisponibles", width="stretch"):
        question_exemple = "Quels carburants sont les plus indisponibles dans les départements ?"

st.title("Assistant carburants")
st.caption("Explore les disponibilités et les prix relevés par station.")

if not st.session_state.messages:
    exemples = (
        ("Carburant le plus disponible", "Quel carburant est le plus disponible dans les Hauts-de-Seine ?"),
        ("Graphique des prix par ville", "Trouve le carburant le plus disponible dans les Hauts-de-Seine et trace la distribution de ses prix par ville."),
        ("Carburant le moins disponible", "Quel carburant est le moins disponible dans tous les départements ?"),
    )
    for colonne, (libelle, exemple) in zip(st.columns(len(exemples)), exemples):
        if colonne.button(libelle, width="stretch"):
            question_exemple = exemple

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.text(message["contenu"])
        else:
            if message["etapes"]:
                with st.expander("Étapes d’exécution"):
                    for etape in message["etapes"]:
                        st.write(etape)
            afficher_reponse(message)

question = st.chat_input("Pose une question sur les carburants…", max_chars=4000) or question_exemple
if question and question.strip():
    question = question.strip()
    st.session_state.messages.append({"role": "user", "contenu": question})
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        progression = st.status("L’agent examine la question…", expanded=True)
        resultat = interroger(question, progression)
        afficher_reponse(resultat)
    st.session_state.messages.append({"role": "assistant", **resultat})
