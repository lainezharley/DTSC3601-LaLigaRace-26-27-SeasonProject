"""
AWS Lambda: the whole weekly/hourly pipeline in one function.

  fetch current-season matches (football-data.org)
    -> build pre-match features (form, goal diff, rest)
    -> predict Home/Draw/Away probabilities for every remaining fixture
    -> Monte Carlo simulate the rest of the season
    -> write latest.json (+ append to history.json) to S3 for the dashboard

Pure Python standard library + boto3 (already in Lambda), so no layers needed.

Environment variables (set in the Lambda console):
  API_KEY   football-data.org token
  BUCKET    S3 bucket name
  SEASON    season start year (default 2026)
  N_SIMS    simulations per run (default 5000)

Local test (no AWS):  python lambda_function.py --local matches.json
"""
import json
import math
import os
import random
import sys
import urllib.request
from datetime import datetime, timezone

API_BASE = "https://api.football-data.org/v4"
COMPETITION = "PD"
FORM_WINDOW = 5
REMAINING = {"SCHEDULED", "TIMED", "POSTPONED"}


# ---------- data ----------
def fetch_matches(season, api_key):
    """Download every La Liga match for one season from football-data.org.

    Args:
        season (str | int): Season start year, e.g. 2026 for 2026/27.
        api_key (str): football-data.org token (read from an environment
            variable by the handler, never hard-coded).

    Returns:
        list[dict]: Raw match dicts from the API (past results and future
        fixtures together).
    """
    req = urllib.request.Request(
        f"{API_BASE}/competitions/{COMPETITION}/matches?season={season}",
        headers={"X-Auth-Token": api_key},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)["matches"]


def parse(matches):
    """Flatten raw API matches into simple dicts, sorted by kickoff time.

    Returns:
        list[dict]: Keys: date, home, away, hs / as (final goals, None if
        not played), status, md (matchday number).
    """
    out = []
    for m in matches:
        ft = (m.get("score") or {}).get("fullTime") or {}
        out.append({
            "date": m["utcDate"],
            "home": m["homeTeam"]["name"],
            "away": m["awayTeam"]["name"],
            "hs": ft.get("home"),
            "as": ft.get("away"),
            "status": m["status"],
            "md": m.get("matchday"),
        })
    out.sort(key=lambda x: x["date"])
    return out


# ---------- features ----------
def team_snapshot(finished, team):
    """Form (pts), avg goal diff over last N finished matches, for one team."""
    games = [g for g in finished if team in (g["home"], g["away"])][-FORM_WINDOW:]
    pts, diffs = 0, []
    for g in games:
        gf, ga = (g["hs"], g["as"]) if g["home"] == team else (g["as"], g["hs"])
        pts += 3 if gf > ga else (1 if gf == ga else 0)
        diffs.append(gf - ga)
    return pts, (sum(diffs) / len(diffs) if diffs else 0.0)


# ---------- model ----------
def predict_proba(model, x):
    """Home/Draw/Away probabilities for one match, in plain Python.

    Standardizes the 6 features with the saved mean/scale, applies the
    logistic-regression coefficients, then a softmax so the three
    probabilities sum to 1.

    Args:
        model (dict): Contents of model.json.
        x (list[float]): [home_form, away_form, home_gd, away_gd,
            home_rest, away_rest], in the same order used for training.

    Returns:
        dict: {"A": p_away, "D": p_draw, "H": p_home}.
    """
    z = [(v - m) / s for v, m, s in zip(x, model["mean"], model["scale"])]
    logits = [sum(c * v for c, v in zip(row, z)) + b
              for row, b in zip(model["coef"], model["intercept"])]
    top = max(logits)
    exps = [math.exp(l - top) for l in logits]
    tot = sum(exps)
    return dict(zip(model["classes"], [e / tot for e in exps]))  # keys A/D/H


# ---------- simulation ----------
def simulate(table, fixtures, probs, n_sims, seed=None):
    """Monte Carlo simulation of the rest of the season.

    Each simulated season samples every remaining fixture from its
    Home/Draw/Away probabilities, awards 3/1/0 points, and records which
    club finishes first (a tiny random jitter breaks ties).

    Args:
        table (dict): team -> {"pts", "gd", "played"} as of now.
        fixtures (list[dict]): Remaining matches.
        probs (list[dict]): One probability dict per fixture, same order.
        n_sims (int): Number of simulated seasons.
        seed (int | None): Optional seed for reproducible runs.

    Returns:
        dict: team -> share of simulated seasons won (sums to 1).
    """
    rng = random.Random(seed)
    wins = {t: 0 for t in table}
    for _ in range(n_sims):
        pts = {t: v["pts"] + rng.random() * 0.01 for t, v in table.items()}  # jitter breaks ties
        for h, a, p in zip(fixtures_h(fixtures), fixtures_a(fixtures), probs):
            r = rng.random()
            if r < p["H"]:
                pts[h] += 3
            elif r < p["H"] + p["D"]:
                pts[h] += 1
                pts[a] += 1
            else:
                pts[a] += 3
        wins[max(pts, key=pts.get)] += 1
    return {t: w / n_sims for t, w in wins.items()}


def fixtures_h(f):
    """List of home-team names for a list of fixtures."""
    return [x["home"] for x in f]


def fixtures_a(f):
    """List of away-team names for a list of fixtures."""
    return [x["away"] for x in f]


# ---------- pipeline ----------
def run_pipeline(matches, model, n_sims=5000):
    """Core pipeline: current table -> features -> predictions -> simulation.

    Args:
        matches (list[dict]): Output of parse().
        model (dict): Contents of model.json.
        n_sims (int): Simulated seasons (default 5000).

    Returns:
        dict: updated_utc, matches_finished, matches_remaining, n_sims,
        model_test_accuracy and a "teams" list (team, played, pts, gd,
        title_prob) ordered by the current table.
    """
    finished = [m for m in matches if m["status"] == "FINISHED" and m["hs"] is not None]
    remaining = [m for m in matches if m["status"] in REMAINING]

    table = {}
    for m in matches:
        for t in (m["home"], m["away"]):
            table.setdefault(t, {"pts": 0, "gd": 0, "played": 0})
    for m in finished:
        h, a = table[m["home"]], table[m["away"]]
        h["played"] += 1; a["played"] += 1
        h["gd"] += m["hs"] - m["as"]; a["gd"] += m["as"] - m["hs"]
        if m["hs"] > m["as"]: h["pts"] += 3
        elif m["hs"] < m["as"]: a["pts"] += 3
        else: h["pts"] += 1; a["pts"] += 1

    snap = {t: team_snapshot(finished, t) for t in table}
    rest = min(7, model["rest_cap"])  # future fixtures: assume a normal weekly gap
    probs = []
    for m in remaining:
        hf, hg = snap[m["home"]]
        af, ag = snap[m["away"]]
        probs.append(predict_proba(model, [hf, af, hg, ag, rest, rest]))

    title = simulate(table, remaining, probs, n_sims)
    standings = sorted(table.items(), key=lambda kv: (-kv[1]["pts"], -kv[1]["gd"]))
    return {
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "matches_finished": len(finished),
        "matches_remaining": len(remaining),
        "n_sims": n_sims,
        "model_test_accuracy": model.get("test_accuracy"),
        "teams": [
            {"team": t, "played": v["played"], "pts": v["pts"], "gd": v["gd"],
             "title_prob": round(title[t], 4)}
            for t, v in standings
        ],
    }


# ---------- season history (backfill) ----------
def as_of(matches, k):
    """View of the season as it stood after matchday k: later results are
    hidden and those fixtures count as still to be played."""
    out = []
    for m in matches:
        if m["status"] == "FINISHED" and m.get("md") is not None and m["md"] > k:
            m = dict(m, status="SCHEDULED", hs=None, **{"as": None})
        out.append(m)
    return out


def complete_matchdays(matches):
    """Matchday numbers in which every fixture has been played."""
    totals, done = {}, {}
    for m in matches:
        if m.get("md") is None:
            continue
        totals[m["md"]] = totals.get(m["md"], 0) + 1
        done[m["md"]] = done.get(m["md"], 0) + (m["status"] == "FINISHED")
    return sorted(md for md in totals if done[md] == totals[md])


def update_season_history(matches, model, existing, n_sims=1000):
    """Add one entry per completed matchday that is not stored yet, plus a
    'Start' entry (md 0) so the chart begins with every club level."""
    have = {e["md"] for e in existing}
    wanted = [0] + complete_matchdays(matches)
    new = []
    for k in wanted:
        if k in have:
            continue
        view = as_of(matches, k)
        res = run_pipeline(view, model, n_sims)
        dates = [m["date"] for m in matches if m["status"] == "FINISHED"
                 and m.get("md") is not None and m["md"] <= k]
        new.append({"md": k, "date": max(dates) if dates else None,
                    "probs": {t["team"]: t["title_prob"] for t in res["teams"]}})
    return sorted(existing + new, key=lambda e: e["md"])


def lambda_handler(event, context):
    """AWS Lambda entry point, triggered by EventBridge every 30 minutes.

    Loads model.json, fetches the current season, runs the pipeline, checks
    that the title probabilities sum to ~1 (raises an error otherwise so the
    failure shows in the logs), and writes latest.json, history.json and
    season_history.json to the S3 bucket named in the BUCKET variable.
    """
    import boto3
    s3 = boto3.client("s3")
    bucket = os.environ["BUCKET"]
    with open(os.path.join(os.path.dirname(__file__), "model.json")) as f:
        model = json.load(f)

    matches = parse(fetch_matches(os.environ.get("SEASON", "2026"), os.environ["API_KEY"]))
    result = run_pipeline(matches, model, int(os.environ.get("N_SIMS", "5000")))

    # sanity check (monitoring): probabilities must sum to ~1
    total = sum(t["title_prob"] for t in result["teams"])
    if abs(total - 1.0) > 0.02:
        raise ValueError(f"Title probabilities sum to {total:.3f}, expected ~1.0")

    put = lambda key, obj: s3.put_object(
        Bucket=bucket, Key=key, Body=json.dumps(obj).encode(),
        ContentType="application/json", CacheControl="no-cache")
    put("latest.json", result)

    try:
        history = json.load(s3.get_object(Bucket=bucket, Key="history.json")["Body"])
    except s3.exceptions.NoSuchKey:
        history = []
    history.append({"t": result["updated_utc"],
                    "finished": result["matches_finished"],
                    "probs": {x["team"]: x["title_prob"] for x in result["teams"]}})
    put("history.json", history[-200:])

    # one point per completed matchday, so the chart tells the whole season
    try:
        season_hist = json.load(s3.get_object(Bucket=bucket, Key="season_history.json")["Body"])
    except s3.exceptions.NoSuchKey:
        season_hist = []
    season_hist = update_season_history(matches, model, season_hist)
    put("season_history.json", season_hist)

    print(f"OK finished={result['matches_finished']} remaining={result['matches_remaining']}")
    return {"statusCode": 200, "body": "ok"}


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--local":
        with open(sys.argv[2]) as f:
            raw = json.load(f)
        with open("model.json") as f:
            mdl = json.load(f)
        out = run_pipeline(parse(raw["matches"] if isinstance(raw, dict) else raw), mdl, 3000)
        for t in out["teams"][:8]:
            print(f"{t['team']:<28}{t['pts']:>4} pts   title {t['title_prob']:.1%}")
        print("sum of probs:", round(sum(t["title_prob"] for t in out["teams"]), 3))
        hist = update_season_history(parse(raw["matches"] if isinstance(raw, dict) else raw), mdl, [])
        top = out["teams"][0]["team"]
        print("matchday history for", top, [round(e["probs"][top], 3) for e in hist])
