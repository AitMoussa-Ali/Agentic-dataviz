import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Carburants")
CSV_NETTOYE = Path(__file__).resolve().parents[1] / "data" / "carburants_nettoyes.csv"
CARBURANTS = ("Gazole", "SP95", "E85", "GPLc", "E10", "SP98")


def normaliser(valeur: str) -> str:
    ascii_valeur = unicodedata.normalize("NFKD", valeur).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", ascii_valeur.lower()).strip()


def lire_stations():
    if not CSV_NETTOYE.is_file():
        raise FileNotFoundError("Exécute le nettoyage du notebook pour générer carburants_nettoyes.csv.")
    with CSV_NETTOYE.open(encoding="utf-8", newline="") as fichier:
        yield from csv.DictReader(fichier, delimiter=";")


def classement(departement: str, *, maximum: bool) -> str:
    cible = normaliser(departement)
    tous = cible in {"tous", "tous les departements", "france"}
    effectifs = Counter(dict.fromkeys(CARBURANTS, 0))
    total = 0
    nom = "Tous les départements"
    for station in lire_stations():
        if not tous and normaliser(station["Département"]) != cible:
            continue
        if not station["Carburants disponibles"]:
            continue
        if not tous:
            nom = station["Département"]
        effectifs.update({fuel.strip() for fuel in station["Carburants disponibles"].split(",")})
        total += 1
    if not total:
        return f"Aucune disponibilité renseignée pour {departement}. Vérifie le nom du département."
    extremum = (max if maximum else min)(effectifs[fuel] for fuel in CARBURANTS)
    carburants = [fuel for fuel in CARBURANTS if effectifs[fuel] == extremum]
    sens = "les plus disponibles" if maximum else "les moins disponibles"
    return f"{nom} — {', '.join(carburants)} : {sens}, {extremum} stations sur {total} par carburant."


@mcp.tool()
def hello(name: str) -> str:
    """Salue la personne dont le nom est fourni."""
    return f"Hello {name}!"


@mcp.tool()
def carburant_plus_disponible(departement: str) -> str:
    """Identifie le carburant proposé par le plus de stations dans le département donné."""
    return classement(departement, maximum=True)


@mcp.tool()
def carburant_moins_disponible(departement: str = "Tous les départements") -> str:
    """Identifie le carburant proposé par le moins de stations dans un département ou dans la France entière."""
    return classement(departement, maximum=False)


@mcp.tool()
def distribution_prix_par_ville(departement: str, carburant: str) -> str:
    """Prépare la visualisation des prix par ville pour un carburant et un département. Renvoie un texte JSON."""
    fuel = next((nom for nom in CARBURANTS if normaliser(nom) == normaliser(carburant)), None)
    if fuel is None:
        return json.dumps({"erreur": f"Carburant inconnu. Choix : {', '.join(CARBURANTS)}."}, ensure_ascii=False)

    nom_departement = departement
    points = []
    for station in lire_stations():
        if normaliser(station["Département"]) != normaliser(departement):
            continue
        nom_departement = station["Département"]
        prix = json.loads(station["prrix"] or "{}").get(fuel)
        if prix is not None and station["Ville"]:
            points.append({"ville": station["Ville"], "prix": prix})

    if not points:
        return json.dumps({"erreur": f"Aucun prix disponible pour {fuel} dans {departement}."}, ensure_ascii=False)
    return json.dumps(
        {"departement": nom_departement, "carburant": fuel, "points": points},
        ensure_ascii=False,
    )


def compter_indisponibilites(stations) -> dict[str, int]:
    compte = Counter(dict.fromkeys(CARBURANTS, 0))
    for station in stations:
        compte.update(json.loads(station["carburants_indisponibles_detail"] or "{}").keys())
    return {carburant: compte[carburant] for carburant in CARBURANTS}


@mcp.tool()
def carburants_plus_indisponibles() -> str:
    """Prépare le graphique des carburants les plus signalés comme indisponibles, tous départements confondus. Renvoie un texte JSON avec les nombres de stations par carburant."""
    return json.dumps({"stations_signalant_une_indisponibilite": compter_indisponibilites(lire_stations())})


@mcp.tool()
def make_dashboard() -> str:
    """Prépare le tableau de bord des carburants avec deux graphiques, disponibilité par département et indisponibilités signalées. Renvoie les données en texte JSON."""
    stations = list(lire_stations())
    effectifs = {}
    for station in stations:
        if station["Carburants disponibles"]:
            compte = effectifs.setdefault(station["Département"], Counter())
            compte.update(set(station["Carburants disponibles"].split(",")))

    premiers = Counter(dict.fromkeys(CARBURANTS, 0))
    for compte in effectifs.values():
        maximum = max(compte.values())
        premiers.update(carburant for carburant in CARBURANTS if compte[carburant] == maximum)

    return json.dumps({
        "departements_ou_le_carburant_arrive_en_tete": dict(premiers),
        "stations_signalant_une_indisponibilite": compter_indisponibilites(stations),
    })


if __name__ == "__main__":
    mcp.run(transport="stdio")
