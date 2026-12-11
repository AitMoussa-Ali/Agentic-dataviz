import json
import os
import re
import unicodedata
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import httpx
import pandas as pd
import plotly.express as px
from dotenv import dotenv_values
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

RACINE = Path(__file__).resolve().parent
CSV_NETTOYE = RACINE / "data" / "carburants_nettoyes.csv"
CARBURANTS = ("Gazole", "SP95", "E85", "GPLc", "E10", "SP98")
TOUS = "Tous les départements"
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "comparaison": {"enum": ["plus", "moins", "aucune"]},
        "graphique": {"type": "boolean"},
        "tous_departements": {"type": "boolean"},
    },
    "required": ["comparaison", "graphique", "tous_departements"],
}


def normaliser(texte: str) -> str:
    sans_accents = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", sans_accents.lower()).strip()


def stations() -> pd.DataFrame:
    colonnes = ["Département", "Ville", "Carburants disponibles", "prrix"]
    try:
        return pd.read_csv(CSV_NETTOYE, sep=";", usecols=colonnes)
    except FileNotFoundError as erreur:
        raise FileNotFoundError(
            "Exécute la section nettoyage de notebooks/01_exploration.ipynb "
            "pour générer data/carburants_nettoyes.csv."
        ) from erreur


def stations_du_departement(departement: str) -> pd.DataFrame:
    table = stations()
    if departement == TOUS:
        return table
    return table.loc[table["Département"].map(normaliser).eq(normaliser(departement))]


def classement(departement: str, *, maximum: bool) -> dict:
    listes = stations_du_departement(departement)["Carburants disponibles"].dropna()
    if listes.empty:
        return {"erreur": f"Aucune disponibilité renseignée pour {departement}."}

    effectifs = (
        listes.str.split(",").explode().str.strip().value_counts()
        .reindex(CARBURANTS, fill_value=0)
    )
    nombre = effectifs.max() if maximum else effectifs.min()
    return {
        "departement": departement,
        "carburants": effectifs.index[effectifs.eq(nombre)].tolist(),
        "nombre_stations": int(nombre),
        "stations_renseignees": len(listes),
    }


@tool
def carburant_plus_disponible(departement: str) -> dict:
    """Trouve le carburant proposé par le plus de stations dans un département."""
    return classement(departement, maximum=True)


@tool
def carburant_moins_disponible(departement: str) -> dict:
    """Trouve le carburant proposé par le moins de stations dans le périmètre demandé."""
    return classement(departement, maximum=False)


@tool
def distribution_prix_par_ville(departement: str, carburant: str) -> dict:
    """Crée un graphique HTML des prix d'un carburant par ville dans un département."""
    if carburant not in CARBURANTS:
        return {"erreur": f"Carburant inconnu. Choix possibles : {', '.join(CARBURANTS)}."}
    if departement == TOUS:
        return {"erreur": "Choisis un département pour comparer les prix par ville."}

    colonne = f"Prix {carburant}"
    prix = stations_du_departement(departement)[["Ville", "prrix"]].copy()
    prix[colonne] = prix.pop("prrix").map(
        lambda valeur: json.loads(valeur).get(carburant), na_action="ignore"
    )
    prix = prix.dropna(subset=["Ville", colonne])
    if prix.empty:
        return {"erreur": f"Aucun prix renseigné pour {carburant} dans le département {departement}."}

    villes = prix.groupby("Ville")[colonne].median().sort_values().index.tolist()
    fig = px.box(
        prix, x=colonne, y="Ville", points="all", category_orders={"Ville": villes},
        labels={colonne: "Prix affiché (€/L)"},
        title=f"{carburant} · Distribution des prix par ville · {departement}",
        template="plotly_white", height=max(450, 110 + 27 * len(villes)),
        color_discrete_sequence=["#0E7490"],
    )
    fig.update_layout(margin=dict(l=30, r=35, t=70, b=50))
    fig.update_xaxes(tickformat=".3f")
    dossier = RACINE / "assets"
    dossier.mkdir(exist_ok=True)
    chemin = dossier / f"distribution_prix_{uuid4().hex}.html"
    fig.write_html(chemin, include_plotlyjs=True)
    return {
        "departement": departement,
        "carburant": carburant,
        "nombre_stations": len(prix),
        "nombre_villes": len(villes),
        "graphique": str(chemin),
    }


class EtatAgent(TypedDict, total=False):
    question: str
    reponse: str
    etapes: list[dict]
    comparaison: str
    graphique: bool
    departement: str
    carburant: str
    dernier_departement: str
    dernier_carburant: str


async def plan_ollama(question: str, contexte: str) -> dict:
    config = dotenv_values(RACINE / ".env")
    base_url = os.getenv("LLM_BASE_URL") or config.get("LLM_BASE_URL") or "http://localhost:11434"
    base_url = base_url.rstrip("/").removesuffix("/v1")
    modele = os.getenv("LLM_MODEL") or config.get("LLM_MODEL") or "gemma4:12b"
    cle = os.getenv("LLM_API_KEY") or config.get("LLM_API_KEY")
    headers = {"Authorization": f"Bearer {cle}"} if cle else {}
    async with httpx.AsyncClient(timeout=90, headers=headers) as client:
        resultat = await client.post(f"{base_url}/api/chat", json={
            "model": modele,
            "stream": False,
            "think": False,
            "format": PLAN_SCHEMA,
            "options": {"temperature": 0, "num_predict": 128},
            "messages": [
                {"role": "system", "content": (
                    "Classe la demande. comparaison vaut plus, moins ou aucune selon "
                    "le classement de disponibilité demandé. graphique indique si un "
                    "graphique de prix est demandé. tous_departements est vrai uniquement "
                    "si la demande couvre explicitement tous les départements."
                )},
                {"role": "user", "content": f"Contexte du fil : {contexte}\nQuestion : {question}"},
            ],
        })
        resultat.raise_for_status()
        return json.loads(resultat.json()["message"]["content"])


async def planifier(etat: EtatAgent) -> dict:
    question = etat["question"].strip()
    texte = f" {normaliser(question)} "
    dernier_departement = etat.get("dernier_departement", "")
    dernier_carburant = etat.get("dernier_carburant", "")
    try:
        intention = await plan_ollama(question, f"{dernier_departement}, {dernier_carburant}")
    except (httpx.HTTPError, ValueError, KeyError):
        intention = {}

    comparaison = intention.get("comparaison", "aucune")
    if " plus disponible" in texte:
        comparaison = "plus"
    elif " moins disponible" in texte:
        comparaison = "moins"

    graphique = intention.get("graphique") is True or any(
        mot in texte for mot in (" graphique ", " distribution ", " plot ", " histogramme ")
    )
    departements = sorted(stations()["Département"].unique(), key=len, reverse=True)
    departement = next(
        (nom for nom in departements if f" {normaliser(nom)} " in texte), ""
    )
    departement_explicite = departement
    if not departement:
        tous = intention.get("tous_departements") is True or bool(
            re.search(r" (?:tous|tout|l ensemble) les departements\b", texte)
        )
        departement = TOUS if tous else dernier_departement

    carburant = next(
        (nom for nom in CARBURANTS if f" {normaliser(nom)} " in texte), dernier_carburant
    )
    reponse = ""
    if comparaison not in {"plus", "moins"} and not graphique:
        reponse = "Je peux comparer la disponibilité des carburants ou tracer leurs prix par ville."
    elif not departement:
        reponse = "Quel département veux-tu analyser ?"
    return {
        "comparaison": comparaison,
        "graphique": graphique,
        "departement": departement,
        "carburant": carburant,
        "dernier_departement": departement_explicite or dernier_departement,
        "etapes": [],
        "reponse": reponse,
    }


def comparer(etat: EtatAgent) -> dict:
    outil = carburant_plus_disponible if etat["comparaison"] == "plus" else carburant_moins_disponible
    arguments = {"departement": etat["departement"]}
    resultat = outil.invoke(arguments)
    etape = {"outil": outil.name, "arguments": arguments, "resultat": resultat}
    if "erreur" in resultat:
        return {"etapes": [etape], "reponse": resultat["erreur"], "graphique": False}

    carburants = resultat["carburants"]
    libelle = "plus grande" if etat["comparaison"] == "plus" else "plus faible"
    reponse = (
        f"{resultat['departement']} — {', '.join(carburants)} : "
        f"{libelle} disponibilité ({resultat['nombre_stations']} stations par carburant "
        f"sur {resultat['stations_renseignees']} avec une disponibilité renseignée)."
    )
    if etat["graphique"] and len(carburants) > 1:
        reponse += f" Le graphique porte sur {carburants[0]}, le premier carburant de la liste."
    return {
        "etapes": [etape], "reponse": reponse,
        "carburant": carburants[0], "dernier_carburant": carburants[0],
    }


def tracer(etat: EtatAgent) -> dict:
    carburant = etat["carburant"]
    if not carburant:
        return {"reponse": "Quel carburant veux-tu afficher ?"}
    arguments = {"departement": etat["departement"], "carburant": carburant}
    resultat = distribution_prix_par_ville.invoke(arguments)
    etape = {"outil": distribution_prix_par_ville.name, "arguments": arguments, "resultat": resultat}
    texte = resultat.get("erreur")
    if texte is None:
        texte = (
            f"Graphique des prix pour {carburant} "
            f"({resultat['nombre_stations']} stations, {resultat['nombre_villes']} villes) : "
            f"{resultat['graphique']}"
        )
    return {
        "etapes": [*etat["etapes"], etape],
        "reponse": "\n".join(filter(None, [etat["reponse"], texte])),
        "dernier_carburant": carburant,
    }


def apres_planification(etat: EtatAgent) -> str:
    if etat["reponse"]:
        return END
    if etat["comparaison"] in {"plus", "moins"}:
        return "comparer"
    return "tracer"


graphe = StateGraph(EtatAgent)
graphe.add_node("planifier", planifier)
graphe.add_node("comparer", comparer)
graphe.add_node("tracer", tracer)
graphe.add_edge(START, "planifier")
graphe.add_conditional_edges("planifier", apres_planification, ["comparer", "tracer", END])
graphe.add_conditional_edges("comparer", lambda etat: "tracer" if etat["graphique"] else END, ["tracer", END])
graphe.add_edge("tracer", END)
agent = graphe.compile(checkpointer=InMemorySaver())


async def run_agent(question: str, thread_id: str) -> tuple[str, list[dict]]:
    """Exécute un tour et renvoie la réponse et les appels d'outils de ce tour."""
    resultat = await agent.ainvoke(
        {"question": question},
        config={"configurable": {"thread_id": thread_id}},
    )
    return resultat["reponse"], resultat["etapes"]
