"""
Sepsis Management OpenEnv — robust standalone inference loop
"""

import json
import os
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_PATH = os.path.join(BASE_DIR, "backend_api.py")
OPENENV_PATH = os.path.join(BASE_DIR, "openenv.yaml")
API_BASE = os.environ.get("SEPSIS_API_BASE", "http://127.0.0.1:7860").rstrip("/")
SCENARIOS = ["mild_sepsis", "severe_sepsis", "septic_shock"]

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


def http_json(method: str, path: str, payload=None, timeout: float = 8.0):
    url = f"{API_BASE}{path}"
    data = None
    headers = {"Content-Type": "application/json"}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = Request(url, data=data, headers=headers, method=method)

    try:
        with urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except HTTPError as e:
        try:
            error_body = e.read().decode("utf-8")
        except Exception:
            error_body = str(e)
        raise RuntimeError(f"HTTP {e.code} calling {path}: {error_body}") from e
    except URLError as e:
        raise RuntimeError(f"Could not reach API at {url}: {e}") from e
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON from {url}") from e


def normalize_severity(severity: str) -> str:
    severity = (severity or "").strip().lower()
    mapping = {
        "mild": "mild",
        "mild_sepsis": "mild",
        "severe": "severe",
        "severe_sepsis": "severe",
        "shock": "shock",
        "septic_shock": "shock",
    }
    return mapping.get(severity, severity)


def validate_reset_response(data: Dict) -> None:
    required = ["episode_id", "severity", "state"]
    missing = [k for k in required if k not in data]
    if missing:
        raise RuntimeError(f"/reset response missing keys: {missing}")


def validate_step_response(data: Dict) -> None:
    required = ["reward", "state", "normalized_score", "done", "step_count"]
    missing = [k for k in required if k not in data]
    if missing:
        raise RuntimeError(f"/step response missing keys: {missing}")


def wait_for_backend(timeout: float = 12.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            result = http_json("GET", "/health", timeout=2.0)
            if isinstance(result, dict) and result.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def maybe_start_backend() -> Optional[subprocess.Popen]:
    if wait_for_backend(timeout=1.0):
        return None

    if not os.path.exists(BACKEND_PATH):
        raise RuntimeError(f"backend_api.py not found at {BACKEND_PATH}")

    env = os.environ.copy()
    env.setdefault("PORT", "7860")

    proc = subprocess.Popen([sys.executable, BACKEND_PATH], cwd=BASE_DIR, env=env)

    if not wait_for_backend(timeout=15.0):
        proc.kill()
        raise RuntimeError("Backend did not become ready in time.")

    return proc


def deterministic_action(state: Dict[str, float], history: List[Dict], severity: str) -> str:
    severity = normalize_severity(severity)
    actions_taken = [h["action"] for h in history]
    taken_set = set(actions_taken)

    if "administer_antibiotics" not in taken_set:
        return "administer_antibiotics"

    if state.get("oxygen_saturation", 100) < 90:
        return "oxygen_therapy"

    if (state.get("oxygen_saturation", 100) < 94 or state.get("respiratory_rate", 0) > 22) and actions_taken[-1:] != ["oxygen_therapy"]:
        return "oxygen_therapy"

    if severity == "shock":
        if state.get("mean_arterial_pressure", 100) < 65 and "start_vasopressors" not in taken_set:
            return "start_vasopressors"
        if (state.get("mean_arterial_pressure", 100) < 68 or state.get("lactate", 0) > 3.5) and actions_taken[-1:] != ["give_fluids"]:
            return "give_fluids"
        if "perform_source_control" not in taken_set:
            return "perform_source_control"
    elif severity == "severe":
        if (state.get("mean_arterial_pressure", 100) < 70 or state.get("lactate", 0) > 2.5) and actions_taken[-1:] != ["give_fluids"]:
            return "give_fluids"
        if state.get("sofa_score", 0) >= 4 and "perform_source_control" not in taken_set:
            return "perform_source_control"
    elif severity == "mild":
        if state.get("lactate", 0) > 2.2 or state.get("mean_arterial_pressure", 100) < 70:
            return "give_fluids"
        return "observe"

    if state.get("lactate", 0) > 2.2 or state.get("mean_arterial_pressure", 100) < 70:
        return "give_fluids"
    if state.get("oxygen_saturation", 100) < 96 and actions_taken[-1:] != ["oxygen_therapy"]:
        return "oxygen_therapy"
    return "observe"


def llm_action(state: Dict[str, float], history: List[Dict], severity: str) -> Optional[str]:
    use_llm = os.environ.get("USE_OPENAI_AGENT", "0").lower() in {"1", "true", "yes"}
    if not use_llm or OpenAI is None:
        return None

    model = os.environ.get("MODEL_NAME")
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("API_BASE_URL")
    if not model or not api_key:
        return None

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    allowed = [
        "observe",
        "administer_antibiotics",
        "give_fluids",
        "oxygen_therapy",
        "start_vasopressors",
        "perform_source_control",
        "noop",
    ]

    prompt = (
        "You are a deterministic sepsis-management assistant. "
        "Choose exactly one action from the allowed list and output only the action name. "
        f"Allowed actions: {allowed}. "
        f"Severity={normalize_severity(severity)}. "
        f"Current state={json.dumps(state)}. "
        f"Recent history={json.dumps(history[-3:])}."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": "Return exactly one valid action string and nothing else."},
                {"role": "user", "content": prompt},
            ],
        )
        action = (response.choices[0].message.content or "").strip()
        return action if action in allowed else None
    except Exception:
        return None


def choose_action(state: Dict[str, float], history: List[Dict], severity: str) -> str:
    action = llm_action(state, history, severity)
    if action:
        return action
    return deterministic_action(state, history, severity)


def format_scenario_label(name: str) -> str:
    return name.replace("_", " ").title()


def print_step_line(step_no: int, action: str, reward: float, score: float, done: bool) -> None:
    status = "done" if done else "running"
    print(
        f"[STEP {step_no}] "
        f"Action: {action:<24} | "
        f"Reward: {reward:+0.4f} | "
        f"Score: {score:0.4f} | "
        f"Status: {status}"
    )


def run_episode(scenario: str) -> Tuple[float, List[Dict]]:
    reset = http_json("POST", "/reset", {"scenario": scenario})
    validate_reset_response(reset)

    episode_id = reset["episode_id"]
    severity = normalize_severity(reset["severity"])
    state = reset["state"]
    history: List[Dict] = []

    print(f"[START] Scenario: {format_scenario_label(scenario)} | Severity: {severity} | Episode: {episode_id[:8]}...")

    while True:
        action = choose_action(state, history, severity)
        result = http_json("POST", "/step", {"episode_id": episode_id, "action": action})
        validate_step_response(result)

        reward = float(result["reward"])
        state = result["state"]
        done = bool(result["done"])
        score = float(result["normalized_score"])

        history.append({"action": action, "reward": reward})

        print_step_line(
            step_no=int(result["step_count"]),
            action=action,
            reward=reward,
            score=score,
            done=done,
        )

        if done:
            print(
                f"[END] Scenario: {format_scenario_label(scenario)} | Final Score: {score:0.4f} | Result: {result.get('message', 'finished')}"
            )
            print()
            return score, history


def main() -> None:
    backend_proc = None
    started_locally = False

    try:
        backend_proc = maybe_start_backend()
        started_locally = backend_proc is not None

        if os.path.exists(OPENENV_PATH):
            print(f"[INFO] OpenEnv Spec: {OPENENV_PATH}")
            print()

        scores: List[float] = []
        results: Dict[str, Dict[str, float]] = {}

        for scenario in SCENARIOS:
            score, history = run_episode(scenario)
            scores.append(score)
            results[scenario] = {"normalized_score": round(score, 4), "steps": len(history)}

        final_score = sum(scores) / len(scores) if scores else 0.0

        print(f"[FINAL] Overall Normalized Score: {final_score:0.4f}")
        print(json.dumps({
            "final_normalized_score": round(final_score, 4),
            "scenario_results": results,
            "api_base": API_BASE,
            "backend_started_by_inference": started_locally,
            "llm_mode_enabled": os.environ.get("USE_OPENAI_AGENT", "0").lower() in {"1", "true", "yes"},
        }, indent=2))
    finally:
        if backend_proc is not None:
            backend_proc.send_signal(signal.SIGTERM)
            try:
                backend_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                backend_proc.kill()


if __name__ == "__main__":
    main()
