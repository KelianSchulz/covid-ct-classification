# COVID-19-Klassifikation aus CT-Aufnahmen

[![Tests](https://github.com/KelianSchulz/covid-ct-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/KelianSchulz/covid-ct-classification/actions/workflows/tests.yml)

Ein binärer Bildklassifikator, der vorhersagt, ob eine CT-Aufnahme der Lunge Anzeichen von COVID-19 zeigt oder nicht. Umgesetzt mit PyTorch und Transfer Learning (ResNet18, vortrainiert auf ImageNet).

> **Hinweis:** Dies ist ein Lern- und Portfolio-Projekt. Es ist kein Medizinprodukt und darf nicht zur Diagnose verwendet werden.

**Inhalt:** [Schnellstart](#schnellstart-ausprobieren-ohne-training) · [Anleitung: Projekt Schritt für Schritt starten](#anleitung-projekt-schritt-für-schritt-starten) · [Ergebnisse](#ergebnisse) · [Vorgehen](#vorgehen) · [Projektstruktur](#projektstruktur) · [Einzelne Befehle im Detail](#ausführen) · [Einschränkungen](#einschränkungen)

## Schnellstart: ausprobieren ohne Training

Das Repository enthält ein fertig trainiertes Modell im Ordner `model/`. Zum Ausprobieren braucht man deshalb nur Git und **gestartetes** Docker Desktop, kein Python, keinen Datensatz und kein Training.

```bash
git clone https://github.com/KelianSchulz/covid-ct-classification.git
cd covid-ct-classification
docker compose up --build
```

Beim ersten Mal wird das Docker-Image gebaut, das dauert einige Minuten. Danach:

1. Im Browser `http://127.0.0.1:8000/docs` öffnen
2. `POST /predict` aufklappen und auf **Try it out** klicken
3. Bei `file` eines der Beispielbilder aus dem Ordner `examples/` auswählen
4. Auf **Execute** klicken

Beenden mit `Ctrl + C` und anschließend `docker compose down`.

## Anleitung: Projekt Schritt für Schritt starten

Diese Anleitung ist für alle, die das Modell **selbst trainieren** wollen. Sie führt vom leeren Rechner über Datensatz, Training und MLflow bis zur ersten Vorhersage mit dem eigenen Modell. Alle Befehle werden im Terminal ausgeführt, ab Schritt 1 immer aus dem Projektordner heraus.

### Voraussetzungen

| Was | Wofür |
| --- | --- |
| Git | Repository herunterladen |
| Python 3.11 oder neuer | Daten laden, trainieren, testen |
| Docker Desktop, **gestartet** | MLflow-Server und API als Container |

### Schritt 1: Repository herunterladen

```bash
git clone https://github.com/KelianSchulz/covid-ct-classification.git
cd covid-ct-classification
```

### Schritt 2: Python-Umgebung anlegen und aktivieren

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Danach steht `(.venv)` vor der Eingabezeile. Unter Windows lautet der zweite Befehl `.venv\Scripts\activate`.

### Schritt 3: Abhängigkeiten installieren

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

Unter **Linux ohne Grafikkarte** installiert dieser Befehl standardmäßig die mehrere GB große GPU-Version von PyTorch. Dort vorher die deutlich kleinere CPU-Version installieren und erst dann den Befehl oben ausführen:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Auf macOS und Windows ist das nicht nötig.

### Schritt 4: Datensatz herunterladen

```bash
python src/load_data.py
```

Lädt die CT-Bilder von Kaggle in den Ordner `data/`. Ein Kaggle-Account ist dafür nicht nötig.

### Schritt 5 (optional): Tests ausführen

```bash
pytest
```

Erwartet: alle Tests `passed`.

### Schritt 6: MLflow-Server starten

Docker Desktop muss laufen. Dann in **Terminal 1**:

```bash
docker compose up mlflow --build
```

Beim ersten Mal wird das Docker-Image gebaut, das dauert einige Minuten. Der Server ist danach unter `http://127.0.0.1:5001` erreichbar. Dieses Terminal offen lassen.

### Schritt 7: Modell trainieren

In einem **zweiten Terminal** im Projektordner:

```bash
source .venv/bin/activate
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python src/train.py
```

Das Training läuft 15 Epochen. Am Ende wird das Modell an den MLflow-Server übertragen und dort als `covid-ct-classifier` registriert. Im Browser unter `http://127.0.0.1:5001` erscheinen danach der Lauf (Tab **Experiments**) und das Modell in Version 1 (Tab **Models**).

### Schritt 8 (optional): Modell auswerten

```bash
python src/evaluate_model.py
```

Gibt Precision, Recall und Accuracy auf dem Test-Set aus und speichert die Confusion Matrix in `reports/confusion_matrix.png`.

### Schritt 9: Gesamtes System starten

In **Terminal 1** den laufenden Server mit `Ctrl + C` stoppen und dann beide Container zusammen starten. Damit die API **das eigene, gerade trainierte Modell** vom MLflow-Server lädt und nicht das mitgelieferte aus `model/`, gibt man die Modell-Adresse mit:

```bash
MODEL_URI=models:/covid-ct-classifier/1 docker compose up
```

Jetzt laufen der MLflow-Server und die API mit dem eigenen Modell. Ohne `MODEL_URI=...` nutzt die API das mitgelieferte Modell wie im Schnellstart.

### Schritt 10: Vorhersage ausprobieren

1. Im Browser `http://127.0.0.1:8000/docs` öffnen
2. `POST /predict` aufklappen und auf **Try it out** klicken
3. Bei `file` ein Bild aus `data/COVID/` oder `data/non-COVID/` auswählen
4. Auf **Execute** klicken

Beispielantwort:

```json
{
  "prediction": "COVID",
  "probability": 0.9987
}
```

Die erste Vorhersage dauert etwas länger, weil die API das Modell erst dann vom MLflow-Server lädt.

### Schritt 11: Alles beenden

In Terminal 1 `Ctrl + C` drücken, danach:

```bash
docker compose down
```

### Häufige Probleme

| Meldung | Lösung |
| --- | --- |
| `command not found: python` | Auf macOS heißt der Befehl außerhalb der Umgebung `python3`. Nach Schritt 2 funktioniert `python`. |
| `failed to connect to the docker API` | Docker Desktop ist nicht gestartet. App öffnen und warten, bis die Engine läuft. |
| `port is already allocated` | Port 5001 oder 8000 ist belegt, zum Beispiel durch ein noch laufendes `mlflow ui` oder `uvicorn`. Diese Prozesse beenden. |
| API meldet bei `/predict` einen Fehler beim Laden des Modells | Mit `MODEL_URI=models:/...` gestartet, aber es liegt noch kein Modell auf dem Server. Schritt 6 und 7 ausführen oder ohne `MODEL_URI` starten (mitgeliefertes Modell). |

## Ergebnisse

Finales Modell (ResNet18 mit Fine-Tuning, 15 Epochen, Learning Rate 0,0001, bester Checkpoint nach Validierungsgenauigkeit), registriert in der MLflow Model Registry als `covid-ct-classifier` Version 1, mitgeliefert im Ordner `model/` und einmalig auf dem zurückgehaltenen Test-Set ausgewertet (373 Bilder):

| Kennzahl | Wert |
| --- | --- |
| Test-Accuracy | 98,4 % (367 von 373) |
| Sensitivität (COVID gefunden) | 98,9 % (186 von 188) |
| Spezifität (Non-COVID erkannt) | 97,8 % (181 von 185) |
| Precision (COVID) | 97,9 % (186 von 190) |

![Confusion Matrix](reports/confusion_matrix.png)

Das Modell hat 2 COVID-Fälle übersehen (False Negatives) und 4 Fehlalarme ausgelöst (False Positives).

### Eingefrorener Backbone vs. Fine-Tuning

| Variante | Epochen | Validierungs-Accuracy |
| --- | --- | --- |
| Backbone eingefroren, nur die neue Klassifikationsschicht trainiert | 5 | 0,793 |
| Gesamtes Netz per Fine-Tuning trainiert | 5 | 0,858 |
| Gesamtes Netz per Fine-Tuning trainiert, Learning Rate 0,001 | 15 | 0,957 (beste Epoche), 0,952 auf dem Test-Set |
| Gesamtes Netz per Fine-Tuning trainiert, Learning Rate 0,0001 | 15 | 0,992 (beste Epoche), 0,989 auf dem Test-Set |

Das Entsperren des Backbones hat deutlich geholfen: Die ImageNet-Merkmale sind nicht auf graue CT-Schnittbilder zugeschnitten, und durch das Anpassen des Netzes hat sich das Ergebnis verbessert.

### Learning Rate 0,001 vs. 0,0001 (mit MLflow verglichen)

Mit der ursprünglichen Learning Rate von 0,001 schwankte die Validierungs-Accuracy stark zwischen den Epochen. Meine Vermutung war, dass die Schritte beim Fine-Tuning zu groß sind und eine kleinere Learning Rate zu einem ruhigeren Training führt. Um das zu prüfen, habe ich beide Varianten unter sonst gleichen Bedingungen nacheinander trainiert und Parameter und Metriken jedes Laufs mit MLflow protokolliert.

| Learning Rate | Validierungs-Accuracy über 15 Epochen | Beste Epoche | Test-Accuracy |
| --- | --- | --- | --- |
| 0,001 | 0,766 bis 0,957, springt stark | 0,957 | 95,2 % |
| 0,0001 | 0,917 bis 0,992, steigt gleichmäßig | 0,992 | 98,9 % |

Die Vermutung hat sich bestätigt: Mit 0,0001 ist der Verlauf deutlich stabiler und das Ergebnis auf dem Test-Set besser. Deshalb nutzt das finale Modell diese Learning Rate.

Das finale Modell wurde danach mit denselben Einstellungen noch einmal trainiert, diesmal mit Speicherung in MLflow und Registrierung in der Model Registry. Weil Initialisierung der neuen Schicht, Augmentation und Reihenfolge der Batches zufällig sind, weichen die Zahlen leicht vom Vergleichslauf ab (98,4 % statt 98,9 % Test-Accuracy).

## Datensatz

[SARS-CoV-2 CT scan dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset) von Kaggle: etwa 2.500 CT-Bilder in zwei Klassen (COVID und Non-COVID) als PNG-Dateien. Die beiden Bilder in `examples/` stammen aus dem Test-Set dieses Datensatzes.

- Aufteilung: 70 % Training, 15 % Validierung, 15 % Test
- Der Split ist stratifiziert (in jeder Menge gleiches Klassenverhältnis) und nutzt `random_state=42`, ist also reproduzierbar
- Vor dem Training habe ich die Bildgrößen pro Klasse verglichen, um auszuschließen, dass das Modell die Klassen allein an der Bildgröße unterscheiden kann

## Vorgehen

1. **Vorverarbeitung** (`src/preprocess.py`)
   - Dateipfade und Labels sammeln (0 = Non-COVID, 1 = COVID)
   - In Train / Validation / Test aufteilen, bevor irgendeine Transformation angewendet wird
   - Auf 224 x 224 skalieren, in Tensor umwandeln, mit ImageNet-Mittelwert und -Standardabweichung normalisieren
   - Augmentation nur für das Trainings-Set: zufälliges horizontales Spiegeln, zufällige Rotation bis 10 Grad
   - Eigene PyTorch-`Dataset`-Klasse und `DataLoader` (Batch-Größe 32)
2. **Modell** (`src/model.py`)
   - ResNet18 mit ImageNet-Gewichten
   - Die letzte Fully-Connected-Schicht wird durch eine neue Schicht mit 2 Ausgängen ersetzt
3. **Training** (`src/train.py`)
   - Loss: Cross Entropy, Optimizer: Adam (Learning Rate 0,0001, siehe Vergleich oben)
   - Parameter (Learning Rate, Epochen) und Metriken (Loss und Validierungs-Accuracy pro Epoche, Test-Accuracy) jedes Laufs werden mit MLflow protokolliert
   - Validierung nach jeder Epoche, das beste Modell nach Validierungs-Accuracy wird in `best_model.pth` gespeichert
4. **Auswertung** (`src/evaluate_model.py`)
   - Lädt den besten Checkpoint und wertet einmalig auf dem Test-Set aus
   - Confusion Matrix (gespeichert in `reports/confusion_matrix.png`) und Classification Report (Precision, Recall)

## Projektstruktur

```
.
├── src/                     # gesamter Code
│   ├── load_data.py         # Datensatz von Kaggle nach data/ laden
│   ├── preprocess.py        # Dateien finden, Split, Transforms, Dataset, DataLoader
│   ├── model.py             # ResNet18 mit neuer Klassifikationsschicht
│   ├── train.py             # Trainingsschleife mit Validierung, Checkpoint und MLflow-Tracking
│   ├── evaluate_model.py    # Test-Auswertung, Confusion-Matrix-Plot
│   ├── image_processing.py  # Vorbereitung eines einzelnen Bildes für die Vorhersage
│   └── api.py               # FastAPI-Service: lädt das Modell aus der Registry, Endpoint /predict
├── tests/                   # automatische Tests mit pytest
├── .github/workflows/       # GitHub Actions: führt die Tests bei jedem Push aus
├── reports/                 # Ergebnisse
│   └── confusion_matrix.png # Ergebnisgrafik
├── data/                    # Datensatz (nicht in Git, wird von load_data.py angelegt)
├── mlflow.db                # MLflow-Protokoll aller Läufe (nicht in Git, wird beim Training angelegt)
├── mlruns/                  # von MLflow gespeicherte Modelle (nicht in Git)
├── Dockerfile               # Image für Training, Auswertung, API und MLflow-Server
├── docker-compose.yml       # startet MLflow-Server und API zusammen
├── mlflow_server/           # Daten des MLflow-Servers aus Docker Compose (nicht in Git)
├── model/                   # mitgeliefertes, fertig trainiertes Modell im MLflow-Format (für den Schnellstart)
├── examples/                # zwei Beispielbilder aus dem Test-Set zum Ausprobieren der API
├── requirements.txt         # Abhängigkeiten für Training, Auswertung und API
├── requirements-dev.txt     # zusätzlich zum Entwickeln: pytest, httpx
├── pytest.ini               # pytest-Konfiguration
└── README.md
```

## Ausführen

Die folgenden Abschnitte erklären die einzelnen Befehle im Detail. Für den kompletten Ablauf von Anfang bis Ende siehe [Anleitung](#anleitung-projekt-schritt-für-schritt-starten) oben.

```bash
pip install -r requirements.txt
python src/load_data.py        # lädt den Datensatz von Kaggle nach data/
python src/train.py            # trainiert und speichert best_model.pth
python src/evaluate_model.py   # wertet einmalig auf dem Test-Set aus, speichert die Confusion Matrix in reports/
```

Die Ordner lassen sich über Umgebungsvariablen anpassen:

| Variable | Standard | Inhalt |
| --- | --- | --- |
| `DATA_DIR` | `data` | Datensatz |
| `OUTPUT_DIR` | Projektordner | Checkpoint `best_model.pth` |
| `REPORTS_DIR` | `reports` | Ergebnisgrafiken (Confusion Matrix) |

Alle Befehle werden aus dem Projektordner heraus gestartet. Das Gerät wird automatisch gewählt (CUDA, Apple MPS oder CPU).

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

| Test | Prüft |
| --- | --- |
| `tests/test_image_processing.py` | Ein beliebiges Bild wird in die Form gebracht, die das Modell erwartet (`1 x 3 x 224 x 224`) |
| `tests/test_api.py` | Der Endpoint `/health` antwortet mit Status 200 |

Die Tests brauchen weder den Datensatz noch einen MLflow-Server. Die API lädt das Modell erst bei der ersten Anfrage an `/predict` (Lazy Loading), deshalb lässt sie sich auch ohne Modell starten und testen. Bei jedem Push führt GitHub Actions die Tests automatisch auf einem frischen Linux-Rechner aus (Badge oben).

### Experimente ansehen (MLflow)

Jeder Trainingslauf wird automatisch im MLflow-Experiment `covid-ct-classification` gespeichert und nach seiner Learning Rate benannt (zum Beispiel `lr_0.0001`). Die Oberfläche startet man mit:

```bash
mlflow ui --port 5001
```

Danach im Browser `http://127.0.0.1:5001` öffnen. Dort lassen sich die Läufe auswählen und ihre Kurven (Loss, Validierungs-Accuracy) direkt vergleichen. Port 5001 statt des Standards 5000, weil macOS Port 5000 oft schon belegt.

Am Ende jedes Laufs wird das beste Modell zusätzlich in MLflow gespeichert und in der **Model Registry** unter `covid-ct-classifier` als neue Version registriert. Zu jeder Version ist damit nachvollziehbar, aus welchem Lauf sie stammt und mit welchen Einstellungen sie trainiert wurde. Die Versionen findet man in der Oberfläche unter dem Tab **Models**.


### Modell als API bereitstellen (FastAPI)

`src/api.py` lädt beim Start das registrierte Modell `covid-ct-classifier` (Version 1) aus der MLflow Model Registry und stellt es als Web-API bereit:

```bash
uvicorn api:app --app-dir src --reload
```

| Endpoint | Methode | Funktion |
| --- | --- | --- |
| `/health` | GET | Prüft, ob die API läuft |
| `/predict` | POST | Nimmt ein CT-Bild entgegen und gibt die vorhergesagte Klasse mit Wahrscheinlichkeit zurück |

Ein hochgeladenes Bild wird genauso vorbereitet wie im Training (224 x 224, ImageNet-Normalisierung). Beispielantwort:

```json
{
  "prediction": "COVID",
  "probability": 0.9987
}
```

Unter `http://127.0.0.1:8000/docs` erzeugt FastAPI automatisch eine Testseite, auf der man `/predict` direkt mit einem eigenen Bild ausprobieren kann.

### Komplettes System mit Docker Compose

`docker-compose.yml` startet zwei Container, die zusammenarbeiten:

| Service | Aufgabe | Erreichbar unter |
| --- | --- | --- |
| `mlflow` | MLflow-Tracking-Server mit Model Registry, speichert alles in `mlflow_server/` | `http://127.0.0.1:5001` |
| `api` | FastAPI-Service, lädt das Modell aus `MODEL_URI` (Standard: mitgeliefertes Modell in `model/`) | `http://127.0.0.1:8000/docs` |

```bash
docker compose up --build
```

Die API findet den Server im internen Docker-Netzwerk über den Service-Namen (`MLFLOW_TRACKING_URI=http://mlflow:5000`). Deshalb ist in `api.py` keine Adresse fest eingetragen, und derselbe Code läuft lokal wie im Container.

Damit ein Modell auf dem Server landet, wird das Training einmal gegen den laufenden Server ausgeführt. Das Modell wird dabei an den Server übertragen und dort registriert:

```bash
docker compose up mlflow                                      # Terminal 1
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python src/train.py  # Terminal 2
```

**Woher die API ihr Modell nimmt**, steuert die Umgebungsvariable `MODEL_URI`:

| `MODEL_URI` | Quelle | Wann sinnvoll |
| --- | --- | --- |
| nicht gesetzt (Standard in Docker Compose: `/app/model`) | mitgeliefertes Modell aus `model/` | Ausprobieren ohne Training |
| `models:/covid-ct-classifier/1` | Model Registry auf dem MLflow-Server | eigenes trainiertes Modell nutzen |

Das mitgelieferte Modell ist eine Kopie von `covid-ct-classifier` Version 1 (Test-Accuracy 98,4 %). In einem echten Produktivsystem würde man Modelle nicht in Git ablegen, sondern nur in der Registry bzw. einem Artifact Store. Für ein Demo-Projekt ist das Mitliefern bewusst gewählt, damit man es ohne Training starten kann.

Der Server ist mit `--allowed-hosts` gestartet, damit er neben `localhost` auch Anfragen an den internen Namen `mlflow` beantwortet. Neuere MLflow-Versionen blocken unbekannte Host-Namen sonst zum Schutz vor DNS-Rebinding-Angriffen.

### Mit Docker (nur Auswertung)

Muss man weder Python noch PyTorch selbst einrichten. Das Image enthält nur den Code und die Abhängigkeiten. Den Datensatz hängt man beim Start als Ordner ein, und die Ergebnisse landen in `output/` auf dem Rechner.

```
docker build -t covid-ct-classification .

mkdir -p output
cp best_model.pth output/

docker run --rm \
  -v "$(pwd)/data:/data" \
  -v "$(pwd)/output:/app/output" \
  covid-ct-classification
```

Der Container wertet den Checkpoint auf dem Test-Set aus und schreibt die Confusion Matrix nach `output/`. Er rechnet auf der CPU und kommt dabei auf dieselben Zahlen wie mein lokaler Lauf.

Zum Trainieren im Container hängt man den Befehl hinten an:

```
docker run --rm \
  -v "$(pwd)/data:/data" \
  -v "$(pwd)/output:/app/output" \
  covid-ct-classification python train.py
```

Auf der CPU dauert das deutlich länger als auf einer GPU.


## Einschränkungen

- **Keine Patienten-IDs im Datensatz.** Der Split erfolgt zufällig pro Bild, deshalb können sehr ähnliche Schnitte desselben Patienten sowohl im Trainings- als auch im Test-Set liegen. Die berichtete Test-Accuracy ist daher vermutlich optimistischer, als sie bei komplett neuen Patienten wäre.
- **Ein einzelner Datensatz, keine externe Validierung.** Das Modell wurde nicht an CT-Aufnahmen aus anderen Kliniken oder von anderen Geräten getestet. Dort wäre die Leistung wahrscheinlich geringer.
- **Übersehene Fälle wiegen schwerer.** Im medizinischen Kontext sind False Negatives der kritischere Fehler. Das Modell hat im Test-Set 2 von 188 COVID-Fällen übersehen.

## Mögliche nächste Schritte

- Gruppenbasierter Split, der ähnliche Schnitte zusammenhält (zum Beispiel durch Clustering von Bild-Embeddings)
- Auswertung auf einem zweiten, unabhängigen CT-Datensatz
- Grad-CAM-Visualisierungen, um zu prüfen, ob das Modell auf Lungengewebe achtet und nicht auf Bildartefakte