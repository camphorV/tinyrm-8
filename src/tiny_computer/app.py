"""Interactive step-by-step TinyRM-8 visualizer.

Serves a JSON API plus a single-page HTML interface that shows the reference
emulator and a neural model side by side, including raw continuous
activations and per-step drift telemetry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from tiny_computer.config import (
    BIT_WIDTH,
    DEFAULT_MAX_ROLLOUT_STEPS,
    IDX_HALT,
    MAX_STEP_BATCH,
    MODEL_CONSTRUCTED_NO_SNAP,
    MODEL_CONSTRUCTED_WITH_SNAP,
    MODEL_NAMES,
    NUM_PROGRAM_SLOTS,
    NUM_REGISTERS,
    PROJECT,
    REGISTER_SLICES,
    SCORECARD_JSON,
    SCORECARD_MARKDOWN,
    SLICE_PC,
    STATE_DIM,
    checkpoint_path,
)
from tiny_computer.constructed_machine import (
    ConstructedExecutionEngine,
    InstructionFetchNet,
)
from tiny_computer.emulator import ReferenceEmulator
from tiny_computer.evaluator import available_model_names
from tiny_computer.isa import (
    Instruction,
    MachineState,
    assemble,
    decode_state,
    disassemble,
    encode_program,
    encode_state,
    quantify_state_drift,
)
from tiny_computer.programs import make_fibonacci_program, make_multiplication_program
from tiny_computer.trainable_machine import TrainableRegisterMachine

API_PREFIX: str = PROJECT.api_prefix


# ---------------------------------------------------------------------------
# Request and response models
# ---------------------------------------------------------------------------


class InitRequest(BaseModel):
    """Request body for ``POST /api/init``."""

    program_source: str = Field(description="Assembly source for the program")
    model_name: str = Field(
        default=MODEL_CONSTRUCTED_WITH_SNAP,
        description="Registered model name to step",
    )
    initial_registers: list[int] = Field(
        default_factory=lambda: [0] * NUM_REGISTERS,
        description="Initial register values",
    )
    initial_pc: int = Field(default=0, description="Initial program counter")
    activation_noise_std: float = Field(
        default=0.0, description="Gaussian noise injected into the state each step"
    )
    weight_noise_std: float = Field(
        default=0.0, description="Gaussian noise applied to model weights"
    )


class StepRequest(BaseModel):
    """Request body for ``POST /api/step``."""

    num_steps: int = Field(default=1, description="Number of clock cycles to run")


class NoiseRequest(BaseModel):
    """Request body for ``POST /api/noise``: live noise control."""

    activation_noise_std: float | None = Field(
        default=None, description="Gaussian noise injected into the state each step"
    )
    weight_noise_std: float | None = Field(
        default=None, description="Gaussian noise applied to model weights"
    )


class StepRecord(BaseModel):
    """One clock cycle of telemetry."""

    step: int
    reference: dict[str, object]
    neural: dict[str, object]
    drift: float
    bit_mismatches: list[dict[str, object]]
    activations: dict[str, object]


class InitResponse(BaseModel):
    """Response body for ``POST /api/init``."""

    session_id: str
    model_name: str
    program_source: str
    program_length: int
    state: dict[str, object]


class StepResponse(BaseModel):
    """Response body for ``POST /api/step``."""

    session_id: str
    records: list[StepRecord]
    halted: bool


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class MachineSession:
    """A live stepping session."""

    session_id: str
    model_name: str
    program: list[Instruction]
    rom: torch.Tensor
    reference_state: MachineState
    neural_state: torch.Tensor
    engine: torch.nn.Module
    fetch: InstructionFetchNet
    activation_noise_std: float = 0.0
    weight_noise_std: float = 0.0
    step_index: int = 0
    base_state_dict: dict[str, torch.Tensor] = field(default_factory=dict)


SESSIONS: dict[str, MachineSession] = {}
SESSION_COUNTER: dict[str, int] = {"value": 0}


def _build_engine(model_name: str) -> torch.nn.Module:
    """Instantiate a model by registry name."""
    if model_name == MODEL_CONSTRUCTED_WITH_SNAP:
        return ConstructedExecutionEngine(use_bit_snap=True)
    if model_name == MODEL_CONSTRUCTED_NO_SNAP:
        return ConstructedExecutionEngine(use_bit_snap=False)
    if model_name not in MODEL_NAMES:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")
    path = checkpoint_path(model_name)
    if not path.exists():
        raise HTTPException(
            status_code=400,
            detail=(
                f"Checkpoint for {model_name} not found. "
                "Run scripts/run_phase4_training.py first."
            ),
        )
    engine = TrainableRegisterMachine(use_bit_snap=True)
    engine.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    engine.eval()
    return engine


def _state_payload(state: MachineState) -> dict[str, object]:
    """Render a decoded state for the API."""
    return {
        "pc": state.pc,
        "registers": list(state.registers),
        "registers_binary": [
            format(value, f"0{BIT_WIDTH}b") for value in state.registers
        ],
        "halted": state.halted,
    }


def _activation_payload(tensor: torch.Tensor) -> dict[str, object]:
    """Render raw continuous activations grouped by architectural field."""
    flat = tensor.reshape(-1)
    return {
        "pc": [float(value) for value in flat[SLICE_PC].tolist()],
        "registers": [
            [float(value) for value in flat[register_slice].tolist()]
            for register_slice in REGISTER_SLICES
        ],
        "halt": float(flat[IDX_HALT].item()),
    }


def _bit_mismatches(
    neural: torch.Tensor, reference: MachineState
) -> list[dict[str, object]]:
    """Return the exact bits where the neural state disagrees with the reference."""
    reference_tensor = encode_state(reference)
    neural_bits = (neural.reshape(-1) >= 0.5).to(torch.float32)
    reference_bits = (reference_tensor >= 0.5).to(torch.float32)
    mismatched_indices = torch.nonzero(neural_bits != reference_bits).reshape(-1).tolist()
    mismatches: list[dict[str, object]] = []
    for index in mismatched_indices:
        mismatches.append(
            {
                "index": int(index),
                "field": _field_name(int(index)),
                "neural": float(neural.reshape(-1)[index].item()),
                "reference": float(reference_tensor[index].item()),
            }
        )
    return mismatches


def _field_name(index: int) -> str:
    """Map a state index to a human-readable field name."""
    if index < NUM_PROGRAM_SLOTS:
        return f"PC[{index}]"
    if index < NUM_PROGRAM_SLOTS + NUM_REGISTERS * BIT_WIDTH:
        offset = index - NUM_PROGRAM_SLOTS
        register_index = offset // BIT_WIDTH
        bit_index = offset % BIT_WIDTH
        return f"R{register_index}[{bit_index}]"
    return "HALT"


def _apply_weight_noise(session: MachineSession) -> None:
    """Re-apply the session's weight noise from the pristine weights."""
    if session.weight_noise_std <= 0.0:
        return
    generator = torch.Generator().manual_seed(session.step_index + 1)
    with torch.no_grad():
        for name, tensor in session.engine.state_dict().items():
            base = session.base_state_dict[name]
            noise = torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype)
            tensor.copy_(base + noise * session.weight_noise_std)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(title=PROJECT.display_title, version="0.1.0")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Serve the single-page visualizer."""
    return INDEX_HTML


@app.get(f"{API_PREFIX}/models")
def list_models() -> dict[str, object]:
    """List available models and the scorecard summary."""
    names = available_model_names()
    scorecard_summary: dict[str, object] | None = None
    if SCORECARD_JSON.exists():
        payload = json.loads(SCORECARD_JSON.read_text(encoding="utf-8"))
        scorecard_summary = {
            "machine_name": payload.get("machine_name"),
            "models": {
                name: {
                    "per_step_exact_percent": model_payload.get("per_step", {}).get(
                        "exact_state_match_percent"
                    ),
                    "parameter_count": model_payload.get("parameter_count"),
                }
                for name, model_payload in payload.get("models", {}).items()
            },
        }
    return {
        "machine_name": PROJECT.machine_name,
        "models": names,
        "scorecard": scorecard_summary,
    }


@app.get(f"{API_PREFIX}/presets")
def list_presets() -> dict[str, object]:
    """Return the preset assembly programs."""
    presets: list[dict[str, object]] = []
    for label, a_value, b_value in (
        ("Multiplication 7 x 6", 7, 6),
        ("Multiplication 15 x 17", 15, 17),
    ):
        _, program = make_multiplication_program(a_value, b_value)
        presets.append({"name": label, "source": disassemble(program)})
    for label, num_pairs in (
        ("Fibonacci 6 Pairs (29 steps)", 6),
        ("Fibonacci 250 Pairs (1005 steps)", 250),
    ):
        _, program = make_fibonacci_program(num_pairs)
        presets.append({"name": label, "source": disassemble(program)})
    return {"presets": presets}


@app.post(f"{API_PREFIX}/init", response_model=InitResponse)
def init_machine(request: InitRequest) -> InitResponse:
    """Assemble a program and create a stepping session."""
    try:
        program = assemble(request.program_source)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if not program:
        raise HTTPException(status_code=400, detail="Program is empty")
    if len(program) > NUM_PROGRAM_SLOTS:
        raise HTTPException(
            status_code=400,
            detail=f"Program has {len(program)} instructions, maximum is {NUM_PROGRAM_SLOTS}",
        )
    if len(request.initial_registers) != NUM_REGISTERS:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {NUM_REGISTERS} initial registers",
        )
    for value in request.initial_registers:
        if not 0 <= value < (1 << BIT_WIDTH):
            raise HTTPException(
                status_code=400, detail=f"Register value out of range: {value}"
            )
    if not 0 <= request.initial_pc < NUM_PROGRAM_SLOTS:
        raise HTTPException(
            status_code=400, detail=f"Program counter out of range: {request.initial_pc}"
        )

    engine = _build_engine(request.model_name)
    SESSION_COUNTER["value"] += 1
    session_id = f"session-{SESSION_COUNTER['value']}"
    reference_state = MachineState(
        pc=request.initial_pc,
        registers=list(request.initial_registers),
        halted=False,
    )
    session = MachineSession(
        session_id=session_id,
        model_name=request.model_name,
        program=program,
        rom=encode_program(program),
        reference_state=reference_state,
        neural_state=encode_state(reference_state).unsqueeze(0),
        engine=engine,
        fetch=InstructionFetchNet(),
        activation_noise_std=request.activation_noise_std,
        weight_noise_std=request.weight_noise_std,
        base_state_dict={
            name: tensor.detach().clone()
            for name, tensor in engine.state_dict().items()
        },
    )
    SESSIONS[session_id] = session
    return InitResponse(
        session_id=session_id,
        model_name=request.model_name,
        program_source=disassemble(program),
        program_length=len(program),
        state=_state_payload(reference_state),
    )


@app.post(f"{API_PREFIX}/step/{{session_id}}", response_model=StepResponse)
def step_machine(session_id: str, request: StepRequest) -> StepResponse:
    """Advance a session by ``num_steps`` clock cycles."""
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown session: {session_id}")
    return _advance_session(session, request.num_steps)


@app.post(f"{API_PREFIX}/step", response_model=StepResponse)
def step_active_machine(request: StepRequest) -> StepResponse:
    """Advance the most recently created session.

    This is the bare ``POST /api/step`` route from the specification; the
    session-scoped variant above is used by the browser interface.
    """
    if not SESSIONS:
        raise HTTPException(
            status_code=404,
            detail="No active session. Call POST /api/init first.",
        )
    session = SESSIONS[max(SESSIONS, key=lambda key: int(key.split("-")[1]))]
    return _advance_session(session, request.num_steps)


@app.post(f"{API_PREFIX}/noise")
def set_noise(request: NoiseRequest) -> dict[str, object]:
    """Update the live noise levels of the most recent session."""
    if not SESSIONS:
        raise HTTPException(
            status_code=404,
            detail="No active session. Call POST /api/init first.",
        )
    session = SESSIONS[max(SESSIONS, key=lambda key: int(key.split("-")[1]))]
    if request.activation_noise_std is not None:
        if not 0.0 <= request.activation_noise_std <= 1.0:
            raise HTTPException(
                status_code=400, detail="activation_noise_std must be in [0, 1]"
            )
        session.activation_noise_std = request.activation_noise_std
    if request.weight_noise_std is not None:
        if not 0.0 <= request.weight_noise_std <= 1.0:
            raise HTTPException(
                status_code=400, detail="weight_noise_std must be in [0, 1]"
            )
        session.weight_noise_std = request.weight_noise_std
        if session.weight_noise_std == 0.0:
            with torch.no_grad():
                for name, tensor in session.engine.state_dict().items():
                    tensor.copy_(session.base_state_dict[name])
    return {
        "session_id": session.session_id,
        "activation_noise_std": session.activation_noise_std,
        "weight_noise_std": session.weight_noise_std,
    }


def _advance_session(session: MachineSession, num_steps: int) -> StepResponse:
    """Run ``num_steps`` clock cycles on a session and collect telemetry."""
    if not 1 <= num_steps <= MAX_STEP_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"num_steps must be between 1 and {MAX_STEP_BATCH}",
        )

    records: list[StepRecord] = []
    for _ in range(num_steps):
        session.step_index += 1
        _apply_weight_noise(session)

        session.reference_state = ReferenceEmulator.step(
            session.reference_state, session.program
        )

        with torch.no_grad():
            if session.activation_noise_std > 0.0:
                generator = torch.Generator().manual_seed(session.step_index)
                noise = torch.randn(
                    session.neural_state.shape, generator=generator
                ) * session.activation_noise_std
                session.neural_state = session.neural_state + noise
            fetched = session.fetch(session.neural_state[:, 0:16], session.rom)
            session.neural_state = session.engine(session.neural_state, fetched)

        decoded = decode_state(session.neural_state[0])
        drift = quantify_state_drift(session.neural_state[0])
        records.append(
            StepRecord(
                step=session.step_index,
                reference=_state_payload(session.reference_state),
                neural=_state_payload(decoded),
                drift=drift,
                bit_mismatches=_bit_mismatches(
                    session.neural_state[0], session.reference_state
                ),
                activations=_activation_payload(session.neural_state[0]),
            )
        )
        if session.reference_state.halted and decoded.halted:
            break

    return StepResponse(
        session_id=session.session_id,
        records=records,
        halted=session.reference_state.halted,
    )


@app.get(f"{API_PREFIX}/state/{{session_id}}")
def get_state(session_id: str) -> dict[str, object]:
    """Return the current state of a session."""
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown session: {session_id}")
    decoded = decode_state(session.neural_state[0])
    return {
        "session_id": session_id,
        "step": session.step_index,
        "reference": _state_payload(session.reference_state),
        "neural": _state_payload(decoded),
        "drift": quantify_state_drift(session.neural_state[0]),
        "activations": _activation_payload(session.neural_state[0]),
        "program_source": disassemble(session.program),
    }


@app.get(f"{API_PREFIX}/scorecard")
def get_scorecard() -> dict[str, object]:
    """Return the scorecard JSON and rendered Markdown."""
    if not SCORECARD_JSON.exists():
        raise HTTPException(
            status_code=404,
            detail="Scorecard not found. Run scripts/run_phase5_evaluation.py first.",
        )
    payload = json.loads(SCORECARD_JSON.read_text(encoding="utf-8"))
    markdown = (
        SCORECARD_MARKDOWN.read_text(encoding="utf-8")
        if SCORECARD_MARKDOWN.exists()
        else ""
    )
    return {"scorecard": payload, "markdown": markdown}


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171a21;
    --border: #262b36;
    --text: #e6e9ef;
    --muted: #8b93a7;
    --accent: #4da3ff;
    --good: #3ddc97;
    --bad: #ff5c7a;
    --warn: #ffc857;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: var(--bg);
    color: var(--text);
    font-size: 13px;
  }
  header {
    padding: 14px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
  }
  h1 { font-size: 15px; margin: 0; font-weight: 600; letter-spacing: 0.04em; }
  .tag { color: var(--muted); font-size: 11px; }
  main {
    display: grid;
    grid-template-columns: minmax(280px, 1fr) minmax(420px, 1.6fr);
    gap: 14px;
    padding: 14px;
    align-items: start;
  }
  @media (max-width: 1000px) { main { grid-template-columns: 1fr; } }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
  }
  .panel h2 {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin: 0 0 10px 0;
    font-weight: 600;
  }
  select, textarea, input, button {
    font-family: inherit;
    font-size: 12px;
    background: #0d1016;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 6px 8px;
  }
  textarea { width: 100%; min-height: 210px; resize: vertical; line-height: 1.55; }
  .listing { position: relative; }
  .listing pre {
    min-height: 210px;
    max-height: 260px;
    overflow: auto;
    background: #0d1016;
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 6px 8px;
    line-height: 1.55;
    font-size: 12px;
  }
  .listing pre .line { display: block; padding: 0 4px; border-radius: 3px; }
  .listing pre .line.active {
    background: rgba(77, 163, 255, 0.22);
    outline: 1px solid rgba(77, 163, 255, 0.5);
  }
  .listing pre .lineno { color: #4a5265; display: inline-block; width: 22px; }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #06101c; border-color: var(--accent); font-weight: 600; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }
  .controls { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 10px; }
  table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: 4px 6px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; font-size: 11px; }
  .bits { letter-spacing: 0.12em; color: var(--accent); }
  .bar { height: 6px; background: #0d1016; border-radius: 3px; overflow: hidden; margin-top: 3px; }
  .bar > span { display: block; height: 100%; background: var(--good); }
  .bar.drift > span { background: var(--warn); }
  .mismatch { color: var(--bad); }
  .ok { color: var(--good); }
  .muted { color: var(--muted); }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .scroll { max-height: 320px; overflow: auto; }
  pre { margin: 0; white-space: pre-wrap; word-break: break-word; }
  .line-active { background: rgba(77, 163, 255, 0.16); display: block; }
  .kv { display: flex; justify-content: space-between; gap: 10px; padding: 2px 0; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <span class="tag">Reference emulator and neural execution</span>
</header>
<main>
  <section class="panel">
    <h2>Program</h2>
    <div class="row">
      <select id="preset"></select>
      <select id="model"></select>
    </div>
    <textarea id="source" spellcheck="false"></textarea>
    <div class="listing" style="margin-top:8px">
      <pre id="listing"></pre>
    </div>
    <div class="row" style="margin-top:8px">
      <label class="muted">activation noise</label>
      <input id="activationNoise" type="range" min="0" max="0.2" step="0.01" value="0" />
      <span id="activationNoiseValue" class="muted">0.00</span>
    </div>
    <div class="row">
      <label class="muted">weight noise</label>
      <input id="weightNoise" type="range" min="0" max="0.1" step="0.005" value="0" />
      <span id="weightNoiseValue" class="muted">0.000</span>
    </div>
    <div class="controls">
      <button class="primary" id="init">Reset</button>
      <button data-steps="1">Step +1</button>
      <button data-steps="10">Step +10</button>
      <button data-steps="100">Step +100</button>
      <button data-steps="1000">Run to 1000 / Halt</button>
    </div>
    <div class="row" style="margin-top:10px">
      <span class="muted">step</span><span id="stepIndex">0</span>
      <span class="muted">drift</span><span id="driftValue">0.000000</span>
      <span class="muted">mismatches</span><span id="mismatchCount">0</span>
    </div>
  </section>

  <section class="panel">
    <h2>Registers and Program Counter</h2>
    <div class="grid2">
      <div>
        <table>
          <thead><tr><th>Reference</th><th>Dec</th><th>Binary</th></tr></thead>
          <tbody id="referenceBody"></tbody>
        </table>
      </div>
      <div>
        <table>
          <thead><tr><th>Neural</th><th>Dec</th><th>Binary</th></tr></thead>
          <tbody id="neuralBody"></tbody>
        </table>
      </div>
    </div>
    <div class="row" style="margin-top:10px">
      <span class="muted">PC reference</span><span id="pcReference">0</span>
      <span class="muted">PC neural</span><span id="pcNeural">0</span>
      <span class="muted">HALT</span><span id="haltState">0</span>
    </div>
    <h2 style="margin-top:14px">Activation Bars (neural)</h2>
    <div id="activationBars"></div>
  </section>

  <section class="panel" style="grid-column: 1 / -1">
    <h2>Step Log</h2>
    <div class="scroll">
      <table>
        <thead>
          <tr><th>Step</th><th>Ref PC</th><th>Neural PC</th><th>Ref R0..R3</th>
          <th>Neural R0..R3</th><th>Drift</th><th>Mismatches</th></tr>
        </thead>
        <tbody id="logBody"></tbody>
      </table>
    </div>
  </section>

  <section class="panel" style="grid-column: 1 / -1">
    <h2>Scorecard</h2>
    <div class="scroll"><pre id="scorecard">Run scripts/run_phase5_evaluation.py to populate the scorecard.</pre></div>
  </section>
</main>
<script>
const API = "__API_PREFIX__";
let sessionId = null;

function fmt(value, digits) {
  return Number(value).toFixed(digits);
}

async function loadModels() {
  const response = await fetch(API + "/models");
  const payload = await response.json();
  const select = document.getElementById("model");
  select.innerHTML = "";
  for (const name of payload.models) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    select.appendChild(option);
  }
}

async function loadPresets() {
  const response = await fetch(API + "/presets");
  const payload = await response.json();
  const select = document.getElementById("preset");
  select.innerHTML = "";
  for (const preset of payload.presets) {
    const option = document.createElement("option");
    option.value = preset.source;
    option.textContent = preset.name;
    select.appendChild(option);
  }
  if (payload.presets.length > 0) {
    document.getElementById("source").value = payload.presets[0].source;
  }
}

async function loadScorecard() {
  try {
    const response = await fetch(API + "/scorecard");
    if (!response.ok) { return; }
    const payload = await response.json();
    document.getElementById("scorecard").textContent = payload.markdown;
  } catch (error) {
    console.warn(error);
  }
}

function renderRegisters(targetId, registers, binary) {
  const body = document.getElementById(targetId);
  body.innerHTML = "";
  for (let index = 0; index < registers.length; index += 1) {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>R${index}</td>
      <td>${registers[index]}</td>
      <td class="bits">${binary[index]}</td>`;
    body.appendChild(row);
  }
}

function renderActivations(activations) {
  const container = document.getElementById("activationBars");
  container.innerHTML = "";
  const groups = [
    ["PC", activations.pc],
    ...activations.registers.map((bits, index) => ["R" + index, bits]),
    ["HALT", [activations.halt]],
  ];
  for (const [label, values] of groups) {
    const row = document.createElement("div");
    row.className = "kv";
    const bars = values.map((value) => {
      const width = Math.max(0, Math.min(1, value)) * 100;
      return `<div class="bar" style="flex:1"><span style="width:${width}%"></span></div>`;
    }).join("");
    row.innerHTML = `<span class="muted" style="min-width:44px">${label}</span>
      <span style="display:flex;gap:2px;flex:1">${bars}</span>`;
    container.appendChild(row);
  }
}

function renderListing(activePc) {
  const source = document.getElementById("source").value;
  const lines = source.split(String.fromCharCode(10));
  const container = document.getElementById("listing");
  container.innerHTML = "";
  lines.forEach((text, index) => {
    const span = document.createElement("span");
    span.className = "line" + (index === activePc ? " active" : "");
    const number = document.createElement("span");
    number.className = "lineno";
    number.textContent = String(index).padStart(2, "0");
    span.appendChild(number);
    span.appendChild(document.createTextNode(text || " "));
    container.appendChild(span);
  });
}

function renderRecord(record) {
  document.getElementById("stepIndex").textContent = record.step;
  document.getElementById("driftValue").textContent = fmt(record.drift, 6);
  document.getElementById("mismatchCount").textContent = record.bit_mismatches.length;
  document.getElementById("pcReference").textContent = record.reference.pc;
  document.getElementById("pcNeural").textContent = record.neural.pc;
  document.getElementById("haltState").textContent =
    record.reference.halted ? "1" : "0";
  renderListing(record.reference.pc);
  renderRegisters(
    "referenceBody",
    record.reference.registers,
    record.reference.registers_binary
  );
  renderRegisters(
    "neuralBody",
    record.neural.registers,
    record.neural.registers_binary
  );
  renderActivations(record.activations);

  const body = document.getElementById("logBody");
  const row = document.createElement("tr");
  const mismatchText = record.bit_mismatches.length === 0
    ? '<span class="ok">none</span>'
    : `<span class="mismatch">${record.bit_mismatches
        .map((item) => item.field).join(", ")}</span>`;
  row.innerHTML = `
    <td>${record.step}</td>
    <td>${record.reference.pc}</td>
    <td>${record.neural.pc}</td>
    <td>${record.reference.registers.join(", ")}</td>
    <td>${record.neural.registers.join(", ")}</td>
    <td>${fmt(record.drift, 6)}</td>
    <td>${mismatchText}</td>`;
  body.prepend(row);
}

async function initMachine() {
  const source = document.getElementById("source").value;
  const modelName = document.getElementById("model").value;
  const activationNoise = Number(document.getElementById("activationNoise").value);
  const weightNoise = Number(document.getElementById("weightNoise").value);
  const response = await fetch(API + "/init", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      program_source: source,
      model_name: modelName,
      activation_noise_std: activationNoise,
      weight_noise_std: weightNoise,
    }),
  });
  if (!response.ok) {
    const error = await response.json();
    alert(error.detail || "Failed to initialise");
    return;
  }
  const payload = await response.json();
  sessionId = payload.session_id;
  document.getElementById("logBody").innerHTML = "";
  document.getElementById("stepIndex").textContent = "0";
  document.getElementById("driftValue").textContent = "0.000000";
  document.getElementById("mismatchCount").textContent = "0";
  document.getElementById("pcReference").textContent = payload.state.pc;
  document.getElementById("pcNeural").textContent = payload.state.pc;
  document.getElementById("haltState").textContent = payload.state.halted ? "1" : "0";
  document.getElementById("activationBars").replaceChildren();
  renderListing(payload.state.pc);
  renderRegisters(
    "referenceBody",
    payload.state.registers,
    payload.state.registers_binary
  );
  renderRegisters(
    "neuralBody",
    payload.state.registers,
    payload.state.registers_binary
  );
}

async function stepMachine(numSteps) {
  if (!sessionId) { await initMachine(); }
  if (!sessionId) { return; }
  const response = await fetch(API + "/step/" + sessionId, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ num_steps: numSteps }),
  });
  if (!response.ok) {
    const error = await response.json();
    alert(error.detail || "Failed to step");
    return;
  }
  const payload = await response.json();
  for (const record of payload.records) { renderRecord(record); }
}

document.getElementById("init").addEventListener("click", initMachine);
document.getElementById("preset").addEventListener("change", (event) => {
  document.getElementById("source").value = event.target.value;
});
document.getElementById("activationNoise").addEventListener("input", (event) => {
  document.getElementById("activationNoiseValue").textContent =
    Number(event.target.value).toFixed(2);
  pushNoise();
});
document.getElementById("weightNoise").addEventListener("input", (event) => {
  document.getElementById("weightNoiseValue").textContent =
    Number(event.target.value).toFixed(3);
  pushNoise();
});
document.getElementById("source").addEventListener("input", () => {
  renderListing(-1);
});

async function pushNoise() {
  if (!sessionId) { return; }
  await fetch(API + "/noise", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      activation_noise_std: Number(document.getElementById("activationNoise").value),
      weight_noise_std: Number(document.getElementById("weightNoise").value),
    }),
  });
}
for (const button of document.querySelectorAll("button[data-steps]")) {
  button.addEventListener("click", () => {
    stepMachine(Number(button.dataset.steps));
  });
}

loadModels().then(loadPresets).then(() => {
  renderListing(-1);
  return loadScorecard();
});
</script>
</body>
</html>
"""

INDEX_HTML = (
    INDEX_HTML.replace("__TITLE__", PROJECT.display_title)
    .replace("__API_PREFIX__", API_PREFIX)
)
