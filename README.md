# Audio Analysis, Classification, Recommendation & CVAE Synthesis

Progetto d'esame per l'insegnamento di **Artificial Intelligence From Engineering to Arts**.

## Informazioni Autore

* **Studente**: Valerio Fiorentini
* **Matricola**: 641622
* **Materia**: Artificial Intelligence From Engineering to Arts

---

## Descrizione del Progetto

Il progetto affronta l'analisi avanzata, la classificazione automatica dei generi musicali, la raccomandazione e la generazione di segnali audio basandosi sul dataset **GTZAN**.

### Funzionalità Principali

1. **Analisi Esplorativa dei Dati (EDA)**: Estrazione ed elaborazione delle caratteristiche spettrali (MFCC, Spectrogram, Chroma, Spectral Centroid, Zero Crossing Rate, ecc.).
2. **Classificazione Audio Ottimizzata**: Valutazione di modelli Machine Learning (XGBoost, CatBoost, LightGBM, Random Forest) in **Stratified 5-Fold Cross-Validation** e ottimizzati tramite **RandomizedSearchCV**.
3. **Sistema di Raccomandazione Ponderato**: Algoritmo basato sulla metriche di similarità del coseno e K-Nearest Neighbors sui vettori delle feature audio.
4. **Generazione Audio con CVAE**: Architettura deep learning **Convolutional Variational Autoencoder (CVAE)** ad alta fedeltà a **8000 Hz** con uno spazio latente a **32 dimensioni** per la ricostruzione e sintesi di campioni audio.

---

## Setup dell'Ambiente e Installazione

Il progetto utilizza **uv** come package manager veloce e deterministico per l'ambiente **Python 3.14+**.

```bash
# Sincronizza l'ambiente virtuale e installa le dipendenze
uv sync

# Avvia l'ambiente Jupyter Lab
uv run jupyter lab
```

---

## Struttura del Repository

```text
.
├── analisi_classificazione_generazione_audio.ipynb  # Notebook principale di analisi e modellazione
├── pyproject.toml                                    # Manifest del progetto e dipendenze Python
├── uv.lock                                           # File di lock delle dipendenze uv
├── .gitignore                                        # Esclusione dati pesanti, venv e log
└── README.md                                         # Documentazione del progetto
```
