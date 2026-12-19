import os
import datetime
import pandas as pd
import yfinance as yf
from transformers import pipeline

aktien = ["AAPL", "MSFT", "GOOGL", "AMZN", "SAP.DE", "SIE.DE"]
DATEI = "stimmung.csv"

modell = pipeline("sentiment-analysis", model="ProsusAI/finbert")
heute = datetime.date.today().isoformat()
zeilen = []

for symbol in aktien:
    try:
        news = yf.Ticker(symbol).news or []
    except Exception:
        news = []
    titel = []
    for eintrag in news:
        t = eintrag.get("title") or eintrag.get("content", {}).get("title")
        if t:
            titel.append(t)
    if not titel:
        continue
    bewertungen = modell(titel[:20])
    score = 0.0
    for b in bewertungen:
        if b["label"] == "positive":
            score += b["score"]
        elif b["label"] == "negative":
            score -= b["score"]
    zeilen.append({"datum": heute, "aktie": symbol, "anzahl": len(titel[:20]), "stimmung": round(score / len(bewertungen), 3)})

neu = pd.DataFrame(zeilen)
if os.path.exists(DATEI):
    alt = pd.read_csv(DATEI)
    neu = pd.concat([alt, neu]).drop_duplicates(subset=["datum", "aktie"], keep="last")
neu.to_csv(DATEI, index=False)

# Zusammenfassung der letzten 7 Tage
letzte = neu.copy()
letzte["datum"] = pd.to_datetime(letzte["datum"])
letzte = letzte[letzte["datum"] >= letzte["datum"].max() - pd.Timedelta(days=7)]
zusammen = letzte.groupby("aktie")["stimmung"].mean().round(3).sort_values(ascending=False)
with open("zusammenfassung.txt", "w") as f:
    f.write(f"Durchschnittliche Stimmung der letzten 7 Tage (Stand {heute}):\n")
    f.write(zusammen.to_string())
print(zusammen)
