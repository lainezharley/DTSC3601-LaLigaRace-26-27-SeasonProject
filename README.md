# La Liga Title Race Predictor

**DTSC 3601: Data Science Studio 3 | Team Goop Troop**
Harley Lainez Murillo, Joshua Adeleke, Malamin Drammeh

A tool that estimates each La Liga club's probability of winning the title and keeps the numbers current. A match-outcome model predicts every remaining fixture, a Monte Carlo simulation plays out the rest of the season 5,000 times, and a serverless AWS pipeline re-runs everything every 30 minutes and publishes it to a live dashboard.

# Visit our dashboard:
- http://goop-troop-laliga-predictor202627.s3-website.us-east-2.amazonaws.com/

## What the code does

1. **Ingest** the current season from football-data.org (results and upcoming fixtures).
2. **Build features** per team, using only matches before kickoff: points in the last 5 games (form), average goal difference over the last 5, and rest days.
3. **Predict** Home / Draw / Away probabilities for each remaining fixture (logistic regression, about 45.5% held-out accuracy on a 3-class problem; chance is 33%).
4. **Simulate** the rest of the season thousands of times and count how often each club finishes first.
5. **Publish** `latest.json` and `season_history.json` to S3; a static dashboard reads them.

## Installation

Requires Python 3.9+.
```bash
git clone https://github.com/lainezharley/DTSC3601-LaLigaRace-26-27-SeasonProject.git
cd DTSC3601-LaLigaRace-26-27-SeasonProject
python -m pip install -r requirements.txt
```
Libraries: `requests`, `pandas`, `scikit-learn`, `joblib`.
You also need a free API key from [football-data.org](https://www.football-data.org/client/register). **Never commit your key**; the code ships with a placeholder.

## Usage

**Quick demo, no API key** (synthetic data, finishes in seconds):
```bash
python bin/run_demo.py
```

**Full local pipeline** (real data): paste your key into `API_KEY` in `ingest.py`, then:
```bash
python ingest.py          # download matches        -> data/la_liga.db
python features.py        # build features          -> data/features.csv
python train_model.py     # train Random Forest     -> data/match_outcome_model.joblib
python predict_demo.py    # example prediction
```

## Project structure
```
ingest.py, features.py, train_model.py, predict_demo.py   local pipeline
bin/run_demo.py                                           quick demo (synthetic data)
serverless/lambda_function.py                             the whole pipeline as one Lambda
serverless/train_export.py                                trains logistic regression -> model.json
serverless/dashboard/index.html                           live dashboard (static page on S3)
DOCUMENTATION.md                                          function-level reference
LICENSE                                                   MIT
```

## Contributors
Harley Lainez Murillo, Joshua Adeleke, Malamin Drammeh.

## License
[MIT](LICENSE)

## Contact

Questions? Reach out to:
- Harley Lainez Murillo - hlainezm@charlotte.edu
- Malamin Drammeh - mdramme2@charlotte.edu
- Joshua Adeleke jadelek3@charlotte.edu
