import json

import pandas as pd
import plotly.graph_objects as go
from langchain_core.tools import tool
from plotly.subplots import make_subplots

from agent import CARBURANTS, CSV_NETTOYE, RACINE


@tool
def make_dashboard() -> str:
    """Réunit les classements de disponibilité et d'indisponibilité dans un fichier HTML."""
    df = pd.read_csv(
        CSV_NETTOYE,
        sep=";",
        usecols=["Département", "Carburants disponibles", "carburants_indisponibles_detail"],
    )
    disponibles = df.dropna(subset=["Carburants disponibles"])
    par_departement = (
        disponibles.assign(Carburant=disponibles["Carburants disponibles"].str.split(","))
        .explode("Carburant")
        .groupby(["Département", "Carburant"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CARBURANTS, fill_value=0)
    )
    premiers = (
        par_departement.eq(par_departement.max(axis=1), axis=0).sum().sort_values()
    )
    indisponibles = (
        df["carburants_indisponibles_detail"]
        .dropna()
        .map(lambda valeur: list(json.loads(valeur)))
        .explode()
        .value_counts()
        .reindex(CARBURANTS, fill_value=0)
        .sort_values()
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Disponibilité en tête par département", "Indisponibilités signalées"),
        horizontal_spacing=0.16,
    )
    for colonne, (effectifs, couleur, unite) in enumerate(
        [(premiers, "#0E7490", "départements"), (indisponibles, "#9A3412", "stations")],
        start=1,
    ):
        fig.add_trace(
            go.Bar(
                x=effectifs.tolist(),
                y=effectifs.index.tolist(),
                orientation="h",
                marker_color=couleur,
                text=effectifs.tolist(),
                textposition="outside",
                cliponaxis=False,
                hovertemplate=f"%{{y}} · %{{x}} {unite}<extra></extra>",
            ),
            row=1, col=colonne,
        )
        fig.update_xaxes(
            title_text=f"Nombre de {unite}",
            range=[0, max(1, effectifs.max()) * 1.18],
            gridcolor="#E2E8F0",
            row=1, col=colonne,
        )
    fig.update_layout(
        template="plotly_white",
        title="Disponibilité des carburants",
        showlegend=False,
        height=440,
        margin=dict(t=100, l=80, r=55, b=55),
    )

    chemin = RACINE / "assets" / "dashboard_carburants.html"
    chemin.parent.mkdir(exist_ok=True)
    fig.write_html(chemin, include_plotlyjs=True)
    return str(chemin)
