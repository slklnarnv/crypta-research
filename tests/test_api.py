"""API contract tests (docs/api.md) via TestClient — no trained models required."""

import time

import pytest
from fastapi.testclient import TestClient

from crypta.api.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    j = client.get("/api/health").json()
    assert j["status"] == "ok" and isinstance(j["controller"], bool) and isinstance(j["scorer"], bool)


def test_encrypt_with_trace(client):
    body = {
        "text": "ATTACKATDAWN",
        "trace": True,
        "key": {"rotors": "I II III", "rings": "AAA", "positions": "AAA", "plugboard": "AT", "reflector": "B"},
    }
    j = client.post("/api/encrypt", json=body).json()
    assert len(j["ciphertext"]) == 12
    assert j["key"]["plugboard"] == "AT"
    assert len(j["trace"]) == 12
    step = j["trace"][0]
    assert step["path"][0] == "T"  # input A enters the scrambler already plugged to T
    assert len(step["path"]) == 9 and step["path"][-1] == step["output"]
    assert len(step["positions"]) == 3
    assert j["trace"][0]["positions"][2] == "B"  # first press steps the right rotor A->B
    assert j["trace"][1]["positions"][2] == "C"


def test_challenge_answer_and_race(client):
    j = client.post("/api/challenge", json={"tier": 1, "length": 100, "plugs": 8, "seed": 5}).json()
    assert set(j) >= {"id", "tier", "length", "plugs", "ciphertext", "known"}
    assert j["known"]["positions"] is not None and j["known"]["rotors"] is not None

    answer = client.get(f"/api/challenge/{j['id']}/answer").json()
    assert set(answer) == {"key", "plaintext"} and answer["key"]["rotors"]

    r = client.post("/api/race", json={"challenge_id": j["id"], "policies": ["hc"], "budget": 300_000})
    rid = r.json()["race_id"]
    for _ in range(120):
        time.sleep(1)
        s = client.get(f"/api/race/{rid}").json()
        if s["status"] != "running":
            break
    assert s["status"] == "done"
    run = s["runs"]["hc"]
    assert run["status"] == "solved", run
    assert run["solved_at"] and run["trajectory"] and run["correct"] is not None
    assert set(run["actions"]) >= {"SCREEN", "PROBE", "HC", "SA", "GA", "RING", "POLISH"}

    assert client.get("/api/race/r_nope").status_code == 404
    bad = client.post("/api/race", json={"policies": ["nope"], "budget": 1000})
    assert bad.status_code == 400


def test_field_race(client):
    """The v2 field policy runs through the race machinery (FIELD dispatch)."""
    j = client.post("/api/challenge", json={"tier": 1, "length": 100, "plugs": 8, "seed": 5}).json()
    r = client.post("/api/race", json={"challenge_id": j["id"], "policies": ["field"], "budget": 300_000})
    assert r.status_code == 200
    rid = r.json()["race_id"]
    s = None
    for _ in range(240):
        time.sleep(0.5)
        s = client.get(f"/api/race/{rid}").json()
        if s["status"] != "running":
            break
    assert s is not None and s["status"] == "done"
    run = s["runs"]["field"]
    assert run["status"] in ("solved", "exhausted"), run
    assert run["field_rounds"] >= 1
    assert run["actions"]["FIELD"] >= 1
    assert run["last_action"] in ("FIELD", "RING", "POLISH")


def test_results_shape(client):
    j = client.get("/api/results").json()
    assert set(j) == {"experiments", "screening", "scorer", "controller"}
    assert "tier2" in j["experiments"]
