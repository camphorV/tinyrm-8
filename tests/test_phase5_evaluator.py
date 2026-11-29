"""Phase 5 and 6 gates: evaluator, scorecard, and the FastAPI visualizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from tiny_computer import config
from tiny_computer.app import app
from tiny_computer.config import (
    MODEL_CONSTRUCTED_NO_SNAP,
    MODEL_CONSTRUCTED_WITH_SNAP,
    MODEL_TRAINED_1STEP,
    PROJECT,
    SCORECARD_JSON,
    SCORECARD_MARKDOWN,
    STATE_DIM,
    checkpoint_path,
)
from tiny_computer.constructed_machine import ConstructedExecutionEngine
from tiny_computer.dataset import generate_held_out_transitions
from tiny_computer.evaluator import (
    assert_no_placeholders,
    evaluate_adder_bit_width,
    evaluate_per_step,
    evaluate_rollout,
    evaluate_rollout_suite,
    load_model,
    render_scorecard_markdown,
    run_full_evaluation,
    write_scorecard,
)
from tiny_computer.programs import make_multiplication_program
from tiny_computer.trainable_machine import TrainableRegisterMachine
from tiny_computer.trainer import save_checkpoint


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def trained_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Create an isolated checkpoint for evaluation tests."""
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_random(seed=5)
    save_checkpoint(model, MODEL_TRAINED_1STEP)
    return MODEL_TRAINED_1STEP


def test_constructed_model_per_step_is_exact() -> None:
    """The constructed model must be exact on held-out transitions."""
    dataset = generate_held_out_transitions(500)
    loaded = load_model(MODEL_CONSTRUCTED_WITH_SNAP)
    metrics = evaluate_per_step(loaded, dataset)
    assert metrics["exact_state_match_percent"] == 100.0
    assert metrics["bitwise_accuracy_percent"] == 100.0
    assert metrics["max_absolute_error"] < 1e-6


def test_constructed_no_snap_model_per_step_is_exact() -> None:
    """The no-snap constructed model must also be exact on binary inputs."""
    dataset = generate_held_out_transitions(500)
    loaded = load_model(MODEL_CONSTRUCTED_NO_SNAP)
    metrics = evaluate_per_step(loaded, dataset)
    assert metrics["exact_state_match_percent"] == 100.0


def test_constructed_rollout_is_exact() -> None:
    """A closed-loop constructed rollout must match the emulator."""
    loaded = load_model(MODEL_CONSTRUCTED_WITH_SNAP)
    initial_state, program = make_multiplication_program(7, 6)
    result = evaluate_rollout(loaded, initial_state, program, 40)
    assert result["exact_state_match_percent"] == 100.0
    assert result["max_activation_drift"] == 0.0
    assert result["first_error_step"] is None


def test_rollout_suite_reports_every_horizon() -> None:
    """The rollout suite must report each requested horizon."""
    loaded = load_model(MODEL_CONSTRUCTED_WITH_SNAP)
    result = evaluate_rollout_suite(loaded, horizons=(1, 10))
    assert set(result["per_horizon"].keys()) == {"1", "10"}
    for horizon_payload in result["per_horizon"].values():
        assert horizon_payload["mean_exact_state_match_percent"] == 100.0


def test_adder_evaluation_reports_all_architectures() -> None:
    """The adder evaluation must report every architecture."""
    results = evaluate_adder_bit_width(8, 256, seed=1)
    assert results["constructed_modular_exact_sum_percent"] == 100.0
    assert results["constructed_sequential_exact_sum_percent"] == 100.0
    assert "trainable_modular_exact_sum_percent" in results
    assert "trainable_sequential_exact_sum_percent" in results


def test_full_evaluation_payload_is_finite() -> None:
    """The full evaluation payload must contain no NaN or placeholders."""
    payload = run_full_evaluation(
        model_names=[MODEL_CONSTRUCTED_WITH_SNAP, MODEL_CONSTRUCTED_NO_SNAP],
        horizons=(1, 10),
        noise_sigmas=(1e-3,),
        noise_seeds=1,
        held_out_samples=200,
        include_level1=False,
    )
    assert_no_placeholders(payload)
    assert payload["machine_name"] == PROJECT.machine_name
    assert MODEL_CONSTRUCTED_WITH_SNAP in payload["models"]


def test_scorecard_files_are_written(tmp_path: Path) -> None:
    """The scorecard writer must produce non-empty JSON and Markdown."""
    payload = run_full_evaluation(
        model_names=[MODEL_CONSTRUCTED_WITH_SNAP],
        horizons=(1, 10),
        noise_sigmas=(1e-3,),
        noise_seeds=1,
        held_out_samples=200,
        include_level1=False,
    )
    json_path = tmp_path / "scorecard.json"
    markdown_path = tmp_path / "scorecard.md"
    write_scorecard(payload, json_path, markdown_path)
    assert json_path.exists() and json_path.stat().st_size > 0
    assert markdown_path.exists() and markdown_path.stat().st_size > 0
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["machine_name"] == PROJECT.machine_name
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Table 1" in markdown
    assert "Table 2" in markdown
    assert "Table 3" in markdown
    assert "Table 4" in markdown


def test_scorecard_markdown_contains_no_placeholders() -> None:
    """The rendered Markdown must not contain placeholder text."""
    payload = run_full_evaluation(
        model_names=[MODEL_CONSTRUCTED_WITH_SNAP],
        horizons=(1,),
        noise_sigmas=(1e-3,),
        noise_seeds=1,
        held_out_samples=100,
        include_level1=False,
    )
    markdown = render_scorecard_markdown(payload)
    lowered = markdown.lower()
    assert "placeholder" not in lowered
    assert "todo" not in lowered
    assert "nan" not in lowered


def test_trained_model_loads_from_checkpoint(trained_checkpoint: str) -> None:
    """A saved checkpoint must load and evaluate."""
    dataset = generate_held_out_transitions(200)
    loaded = load_model(trained_checkpoint)
    metrics = evaluate_per_step(loaded, dataset)
    assert 0.0 <= metrics["exact_state_match_percent"] <= 100.0
    assert loaded.parameter_count > 0
    assert loaded.active_parameter_count > 0


def test_missing_checkpoint_raises() -> None:
    """Loading a missing checkpoint must raise a clear error."""
    with pytest.raises(FileNotFoundError):
        load_model("trained_from_perturbed_0.99")


def test_index_page_returns_html(client: TestClient) -> None:
    """``GET /`` must return HTTP 200 with the visualizer."""
    response = client.get("/")
    assert response.status_code == 200
    assert PROJECT.display_title in response.text
    assert "Step +1" in response.text


def test_models_endpoint_lists_constructed_models(client: TestClient) -> None:
    """``GET /api/models`` must list the constructed models."""
    response = client.get(f"{PROJECT.api_prefix}/models")
    assert response.status_code == 200
    payload = response.json()
    assert MODEL_CONSTRUCTED_WITH_SNAP in payload["models"]
    assert MODEL_CONSTRUCTED_NO_SNAP in payload["models"]


def test_presets_endpoint_returns_four_presets(client: TestClient) -> None:
    """``GET /api/presets`` must return the four canonical presets."""
    response = client.get(f"{PROJECT.api_prefix}/presets")
    assert response.status_code == 200
    presets = response.json()["presets"]
    assert len(presets) == 4
    names = [preset["name"] for preset in presets]
    assert "Multiplication 7 x 6" in names
    assert "Fibonacci 250 Pairs (1005 steps)" in names


def test_init_and_step_multiplication(client: TestClient) -> None:
    """``POST /api/init`` and ``POST /api/step`` must run ten steps."""
    _, program = make_multiplication_program(7, 6)
    from tiny_computer.isa import disassemble

    init_response = client.post(
        f"{PROJECT.api_prefix}/init",
        json={
            "program_source": disassemble(program),
            "model_name": MODEL_CONSTRUCTED_WITH_SNAP,
        },
    )
    assert init_response.status_code == 200
    session_id = init_response.json()["session_id"]

    step_response = client.post(
        f"{PROJECT.api_prefix}/step/{session_id}", json={"num_steps": 10}
    )
    assert step_response.status_code == 200
    payload = step_response.json()
    assert len(payload["records"]) == 10
    for record in payload["records"]:
        assert len(record["activations"]["pc"]) == 16
        assert len(record["activations"]["registers"]) == 4
        assert record["drift"] == 0.0
        assert record["bit_mismatches"] == []
        assert record["reference"]["registers"] == record["neural"]["registers"]


def test_init_rejects_invalid_program(client: TestClient) -> None:
    """An invalid program must be rejected with HTTP 400."""
    response = client.post(
        f"{PROJECT.api_prefix}/init",
        json={"program_source": "MULT R0, R1", "model_name": MODEL_CONSTRUCTED_WITH_SNAP},
    )
    assert response.status_code == 400


def test_step_rejects_unknown_session(client: TestClient) -> None:
    """Stepping an unknown session must return HTTP 404."""
    response = client.post(
        f"{PROJECT.api_prefix}/step/does-not-exist", json={"num_steps": 1}
    )
    assert response.status_code == 404


def test_step_rejects_out_of_range_batch(client: TestClient) -> None:
    """Requesting too many steps must return HTTP 400."""
    _, program = make_multiplication_program(3, 4)
    from tiny_computer.isa import disassemble

    init_response = client.post(
        f"{PROJECT.api_prefix}/init",
        json={
            "program_source": disassemble(program),
            "model_name": MODEL_CONSTRUCTED_WITH_SNAP,
        },
    )
    session_id = init_response.json()["session_id"]
    response = client.post(
        f"{PROJECT.api_prefix}/step/{session_id}", json={"num_steps": 5000}
    )
    assert response.status_code == 400


def test_state_endpoint_returns_activations(client: TestClient) -> None:
    """``GET /api/state`` must return raw activations."""
    _, program = make_multiplication_program(5, 5)
    from tiny_computer.isa import disassemble

    init_response = client.post(
        f"{PROJECT.api_prefix}/init",
        json={
            "program_source": disassemble(program),
            "model_name": MODEL_CONSTRUCTED_WITH_SNAP,
        },
    )
    session_id = init_response.json()["session_id"]
    client.post(f"{PROJECT.api_prefix}/step/{session_id}", json={"num_steps": 3})
    response = client.get(f"{PROJECT.api_prefix}/state/{session_id}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["step"] == 3
    assert len(payload["activations"]["pc"]) == 16
    assert len(payload["activations"]["registers"]) == 4


def test_activation_noise_produces_drift(client: TestClient) -> None:
    """Injected activation noise must show up as drift in the telemetry."""
    _, program = make_multiplication_program(7, 6)
    from tiny_computer.isa import disassemble

    init_response = client.post(
        f"{PROJECT.api_prefix}/init",
        json={
            "program_source": disassemble(program),
            "model_name": MODEL_CONSTRUCTED_WITH_SNAP,
            "activation_noise_std": 0.2,
        },
    )
    session_id = init_response.json()["session_id"]
    response = client.post(
        f"{PROJECT.api_prefix}/step/{session_id}", json={"num_steps": 5}
    )
    payload = response.json()
    assert any(record["drift"] > 0.0 for record in payload["records"])


def test_bare_step_endpoint_advances_latest_session(client: TestClient) -> None:
    """The bare ``POST /api/step`` route must advance the newest session."""
    _, program = make_multiplication_program(7, 6)
    from tiny_computer.isa import disassemble

    init_response = client.post(
        f"{PROJECT.api_prefix}/init",
        json={
            "program_source": disassemble(program),
            "model_name": MODEL_CONSTRUCTED_WITH_SNAP,
        },
    )
    session_id = init_response.json()["session_id"]
    response = client.post(f"{PROJECT.api_prefix}/step", json={"num_steps": 10})
    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == session_id
    assert len(payload["records"]) == 10
    assert payload["records"][-1]["step"] == 10


def test_noise_endpoint_updates_live_session(client: TestClient) -> None:
    """``POST /api/noise`` must change the live noise levels."""
    _, program = make_multiplication_program(7, 6)
    from tiny_computer.isa import disassemble

    client.post(
        f"{PROJECT.api_prefix}/init",
        json={
            "program_source": disassemble(program),
            "model_name": MODEL_CONSTRUCTED_WITH_SNAP,
        },
    )
    response = client.post(
        f"{PROJECT.api_prefix}/noise",
        json={"activation_noise_std": 0.15, "weight_noise_std": 0.0},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["activation_noise_std"] == 0.15

    step_response = client.post(f"{PROJECT.api_prefix}/step", json={"num_steps": 3})
    records = step_response.json()["records"]
    assert any(record["drift"] > 0.0 for record in records)


def test_noise_endpoint_rejects_out_of_range(client: TestClient) -> None:
    """Noise levels outside [0, 1] must be rejected."""
    _, program = make_multiplication_program(3, 4)
    from tiny_computer.isa import disassemble

    client.post(
        f"{PROJECT.api_prefix}/init",
        json={
            "program_source": disassemble(program),
            "model_name": MODEL_CONSTRUCTED_WITH_SNAP,
        },
    )
    response = client.post(
        f"{PROJECT.api_prefix}/noise", json={"activation_noise_std": 5.0}
    )
    assert response.status_code == 400


def test_index_page_has_instruction_listing(client: TestClient) -> None:
    """The page must include the active-instruction listing panel."""
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="listing"' in response.text
    assert "renderListing" in response.text
