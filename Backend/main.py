import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path
from uuid import UUID, uuid4

import plotly.graph_objects as go
from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import create_react_agent
from plotly.subplots import make_subplots
from pydantic import BaseModel, Field

RACINE = Path(__file__).resolve().parents[1]
ASSETS = RACINE / "assets"
OUTILS_GRAPHIQUES = {
    "distribution_prix_par_ville", "carburants_plus_indisponibles", "make_dashboard",
}
LOG = logging.getLogger(__name__)

PROMPT = (
    "Tu analyses les carburants et réponds en français. Pour une question sur les données, "
    "appelle toujours l'outil MCP adapté et fonde ta réponse sur son résultat. "
    "Hauts de Seine correspond à Hauts-de-Seine. Pour le moins disponible en France, "
    "passe Tous les départements. Explique simplement toute erreur de l'outil."
)
PROMPT_VIZ = (
    PROMPT + " Pour un dashboard ou tableau de bord, appelle make_dashboard. "
    "Dans le dashboard, le classement de disponibilité compte des départements, "
    "et les indisponibilités comptent des stations. "
    "Pour les carburants les plus indisponibles, appelle carburants_plus_indisponibles. "
    "Pour un graphique des prix, appelle distribution_prix_par_ville avec le département "
    "et le carburant. Si la question demande d'abord quel carburant est le plus ou le moins "
    "disponible, appelle l'outil de classement en premier, puis utilise le nom exact trouvé "
    "dans l'appel de visualisation. Si nécessaire, utilise le contexte de la conversation. "
    "Demande une précision si le département ou le carburant est inconnu. "
    "Résume le résultat sans copier le JSON ni inventer un lien."
)


def choisir_specialiste(etat: MessagesState) -> str:
    question = etat["messages"][-1].content
    demande_visuelle = re.search(
        r"graph|visual|distribut|histogram|indisponib|dashboard|tableau de bord|"
        r"(?:trace|dessine|plot|courbe|figure)\b",
        question, re.IGNORECASE,
    )
    return "visualisation" if demande_visuelle else "analyse"


async def construire_agent():
    config = dotenv_values(RACINE / ".env")
    url = os.getenv("LLM_BASE_URL") or config.get("LLM_BASE_URL") or "http://localhost:11434"
    nom = os.getenv("LLM_MODEL") or config.get("LLM_MODEL") or "gemma4:12b"
    modele = ChatOllama(
        model=nom, base_url=url.rstrip("/").removesuffix("/v1"),
        temperature=0, reasoning=False, client_kwargs={"timeout": 90},
    )
    client = MultiServerMCPClient({
        "carburants": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(RACINE / "MCP" / "mcp_server.py")],
        },
    })
    outils = await client.get_tools()
    analyse = [outil for outil in outils if outil.name.startswith("carburant_")]
    outils_visuels = [*analyse, *(outil for outil in outils if outil.name in OUTILS_GRAPHIQUES)]
    graphe = StateGraph(MessagesState)
    graphe.add_node("analyse", create_react_agent(modele, analyse, prompt=PROMPT))
    graphe.add_node("visualisation", create_react_agent(modele, outils_visuels, prompt=PROMPT_VIZ))
    graphe.add_conditional_edges(START, choisir_specialiste, ["analyse", "visualisation"])
    graphe.add_edge("analyse", END)
    graphe.add_edge("visualisation", END)
    return graphe.compile(checkpointer=InMemorySaver())


def texte_message(message) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(
        bloc["text"] for bloc in message.content
        if isinstance(bloc, dict) and bloc.get("type") == "text"
    )


def figure_prix(donnees: dict) -> go.Figure:
    points = donnees["points"]
    fig = go.Figure(go.Box(
        x=[point["prix"] for point in points],
        y=[point["ville"] for point in points],
        orientation="h",
        boxpoints="all",
        jitter=0.25,
        marker_color="#0E7490",
        name=donnees["carburant"],
    ))
    fig.update_layout(
        template="plotly_white",
        title=f"{donnees['carburant']} · Prix par ville · {donnees['departement']}",
        xaxis_title="Prix (€/L)",
        yaxis_title=None,
        height=max(450, 110 + 25 * len({point["ville"] for point in points})),
    )
    return fig


def figure_disponibilites(donnees: dict) -> go.Figure:
    panneaux = []
    if "departements_ou_le_carburant_arrive_en_tete" in donnees:
        panneaux.append((
            "Disponibilité en tête par département", "Nombre de départements", "#0E7490",
            donnees["departements_ou_le_carburant_arrive_en_tete"],
        ))
    panneaux.append((
        "Indisponibilités signalées", "Nombre de stations", "#9A3412",
        donnees["stations_signalant_une_indisponibilite"],
    ))
    fig = make_subplots(rows=1, cols=len(panneaux), subplot_titles=[p[0] for p in panneaux])
    for col, (_, axe, couleur, compte) in enumerate(panneaux, start=1):
        carburants = sorted(compte, key=compte.get)
        effectifs = [compte[carburant] for carburant in carburants]
        fig.add_trace(go.Bar(
            x=effectifs, y=carburants, orientation="h", marker_color=couleur,
            text=effectifs, textposition="outside", cliponaxis=False,
        ), row=1, col=col)
        fig.update_xaxes(title_text=axe, range=[0, max(1, *effectifs) * 1.18], row=1, col=col)
    fig.update_layout(
        template="plotly_white", height=440, showlegend=False,
        margin=dict(t=85, l=80, r=55, b=55),
    )
    return fig


def creer_html(donnees: dict) -> str:
    fig = figure_prix(donnees) if "points" in donnees else figure_disponibilites(donnees)
    ASSETS.mkdir(exist_ok=True)
    identifiant = uuid4()
    fig.write_html(ASSETS / f"mcp_{identifiant}.html", include_plotlyjs=True)
    return f"/visualisations/{identifiant}"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)


class Reponse(BaseModel):
    thread_id: str
    reponse: str
    outils: list[str] = Field(default_factory=list)
    visualisations: list[str] = Field(default_factory=list)


app = FastAPI(title="Assistant carburants")
app.state.agent = None
initialisation = asyncio.Lock()


@app.get("/health")
async def health():
    return {"status": "ok"}


async def executer_conversation(demande: Question):
    sortie = Reponse(thread_id=demande.thread_id, reponse="")
    if not demande.question.strip():
        sortie.reponse = "Écris une question sur les carburants."
        yield {"type": "reponse", "resultat": sortie.model_dump()}
        return

    try:
        question = HumanMessage(content=demande.question, id=str(uuid4()))
        yield {"type": "agent", "nom": choisir_specialiste({"messages": [question]})}
        if app.state.agent is None:
            async with initialisation:
                if app.state.agent is None:
                    app.state.agent = await construire_agent()

        outils_lances = set()
        outils_termines = set()
        messages = []
        async for espace, etat in app.state.agent.astream(
            {"messages": [question]},
            config={"configurable": {"thread_id": demande.thread_id}, "recursion_limit": 16},
            stream_mode="values",
            subgraphs=True,
        ):
            courant = etat.get("messages", [])
            debut = next((i for i, m in enumerate(courant) if m.id == question.id), None)
            if debut is None:
                continue
            tour = courant[debut + 1:]
            if not espace:
                messages = tour
            for message in tour:
                if isinstance(message, AIMessage):
                    for appel in message.tool_calls:
                        identifiant = appel["id"]
                        if identifiant not in outils_lances:
                            outils_lances.add(identifiant)
                            yield {"type": "outil_demarre", "nom": appel["name"]}
                elif isinstance(message, ToolMessage) and message.tool_call_id not in outils_termines:
                    outils_termines.add(message.tool_call_id)
                    yield {
                        "type": "outil_termine", "nom": message.name, "statut": message.status,
                    }

        if messages:
            sortie.reponse = texte_message(messages[-1])
        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            if message.name:
                sortie.outils.append(message.name)
            if message.status == "error":
                sortie.reponse = sortie.reponse or "Un outil MCP n'a pas pu terminer la demande."
            elif message.name in OUTILS_GRAPHIQUES:
                donnees = json.loads(texte_message(message))
                if "erreur" in donnees:
                    sortie.reponse = donnees["erreur"]
                else:
                    yield {"type": "rendu"}
                    sortie.visualisations.append(await asyncio.to_thread(creer_html, donnees))
        sortie.reponse = sortie.reponse or "L'agent n'a pas pu formuler de réponse."
    except (TimeoutError, ConnectionError):
        LOG.exception("Ollama indisponible")
        sortie.reponse = "Je n'ai pas pu joindre Ollama. Vérifie que le serveur local est lancé."
        yield {"type": "erreur"}
    except Exception:
        LOG.exception("Échec du traitement de la demande")
        sortie.reponse = (
            "La demande n'a pas pu être terminée. Vérifie que le modèle Ollama est disponible "
            "et que l'export nettoyé du notebook a été généré."
        )
        yield {"type": "erreur"}
    yield {"type": "reponse", "resultat": sortie.model_dump()}


@app.post("/chat", response_model=Reponse)
async def discuter(demande: Question):
    async for evenement in executer_conversation(demande):
        if evenement["type"] == "reponse":
            return evenement["resultat"]


@app.post("/chat/stream")
async def discuter_en_direct(demande: Question):
    async def produire():
        async for evenement in executer_conversation(demande):
            yield json.dumps(evenement, ensure_ascii=False) + "\n"

    return StreamingResponse(
        produire(), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/visualisations/{identifiant}", response_class=FileResponse)
async def lire_visualisation(identifiant: UUID):
    chemin = ASSETS / f"mcp_{identifiant}.html"
    if not chemin.is_file():
        raise HTTPException(status_code=404, detail="Visualisation introuvable.")
    return FileResponse(chemin, media_type="text/html")
