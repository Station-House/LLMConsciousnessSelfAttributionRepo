"""Run circuit_analysis.py on Modal GPUs, one container per training stage.

From the repo root::

    uv run --group interp modal run extra_experiments/circuit_analysis/modal_run.py
    uv run --group interp modal run extra_experiments/circuit_analysis/modal_run.py --stages instruct --dtype bfloat16
    # long runs that should survive the laptop going offline:
    uv run --group interp modal run --detach extra_experiments/circuit_analysis/modal_run.py::spawn_all

Each stage runs on its own H200: float32 needs ~30 GB of weights plus full activation
caches, which left no headroom on an A100-80GB. The CSVs are written to the ``csa-circuit-analysis`` Volume under
``<stage>/`` and copied back to ``extra_experiments/circuit_analysis/outputs/``.
Olmo 3 weights are public, so no secret is needed; they are cached in the shared
``huggingface-cache`` Volume.
"""

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Inside the container this file sits at /root/modal_run.py, so only resolve the repo
# layout on the launching machine (the image's local dirs are only read there).
REPO_ROOT = HERE.parents[1] if modal.is_local() else HERE
REMOTE_ROOT = "/root/repo"
RESULTS_DIR = "/results"
HOUR = 60 * 60

# Versions pinned to uv.lock's interp group so the container matches local runs.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.15.0",
        "transformers==5.17.0",
        "transformer-lens==4.4.1",
        "pandas==2.3.3",
        "pyyaml==6.0.3",
        "huggingface-hub==1.16.1",
    )
    # add_local_dir (not add_local_python_source) so the YAML configs ship too.
    .add_local_dir(
        REPO_ROOT / "llm_consciousness_self_attribution",
        f"{REMOTE_ROOT}/llm_consciousness_self_attribution",
        ignore=["**/__pycache__"],
    )
    .add_local_dir(
        HERE,
        f"{REMOTE_ROOT}/extra_experiments/circuit_analysis",
        ignore=["**/__pycache__", "outputs", "*.ipynb"],
    )
)

app = modal.App("csa-circuit-analysis", image=image)
results_vol = modal.Volume.from_name("csa-circuit-analysis", create_if_missing=True)
hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)


@app.function(
    gpu="H200",
    memory=128 * 1024,  # weights are processed on the CPU before moving to the GPU
    timeout=4 * HOUR,
    volumes={RESULTS_DIR: results_vol, "/root/.cache/huggingface": hf_cache_vol},
)
def run_stage(stage: str, dtype: str, skip_patching: bool) -> dict[str, bytes]:
    import sys

    sys.path.insert(0, f"{REMOTE_ROOT}/extra_experiments/circuit_analysis")
    import circuit_analysis

    out_dir = Path(RESULTS_DIR) / stage
    argv = ["--stage", stage, "--dtype", dtype, "--device", "cuda", "--output-dir", str(out_dir)]
    if skip_patching:
        argv.append("--skip-patching")
    paths = circuit_analysis.main(argv)
    results_vol.commit()
    hf_cache_vol.commit()
    return {p.name: p.read_bytes() for p in paths.values()}


@app.local_entrypoint()
def main(stages: str = "sft,dpo,instruct", dtype: str = "float32", skip_patching: bool = False):
    stage_list = [s.strip() for s in stages.split(",") if s.strip()]
    local_out = HERE / "outputs"
    calls = [(stage, dtype, skip_patching) for stage in stage_list]
    for stage, files in zip(stage_list, run_stage.starmap(calls, return_exceptions=True)):
        if isinstance(files, Exception):
            print(f"[{stage}] FAILED: {files!r}")
            continue
        (local_out / stage).mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (local_out / stage / name).write_bytes(data)
            print(f"[{stage}] wrote {local_out / stage / name}")


@app.local_entrypoint()
def spawn_all(stages: str = "sft,dpo,instruct", dtype: str = "float32", skip_patching: bool = False):
    """Fire-and-forget: with ``modal run --detach ...::spawn_all`` the stages keep running
    if the launching machine disconnects. Fetch results with
    ``modal volume get csa-circuit-analysis <stage> extra_experiments/circuit_analysis/outputs/``."""
    for stage in [s.strip() for s in stages.split(",") if s.strip()]:
        call = run_stage.spawn(stage, dtype, skip_patching)
        print(f"[{stage}] spawned {call.object_id}")
