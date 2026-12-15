"""iLab scripts, checked on the Mac: syntax, structure, and dry runs (no Slurm, no GPU)."""

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from gg.config import load_config

ROOT = Path(__file__).resolve().parents[1]
ILAB = ROOT / "ilab"
SHELL_FILES = sorted([*ILAB.glob("*.sh"), *(ILAB / "jobs").glob("*.sbatch")])
SBATCH_FILES = sorted((ILAB / "jobs").glob("*.sbatch"))
JOB_GPUS = {"check_gpu": 1, "stage2": 2, "stage2_sweep": 2, "stage3_tiny": 1, "stage3": 3}


def run(cmd, tmp_path, extra_env=None, **kw):
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GG_SCRATCH": str(tmp_path / "scratch"),
        "GG_ROOT": str(ROOT),
        "GG_DRY_RUN": "1",
    }
    (tmp_path / "scratch").mkdir(exist_ok=True)
    env.update(extra_env or {})
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60, **kw)


# -- syntax and structure ---------------------------------------------------------------


def test_expected_files_exist():
    names = {p.name for p in SHELL_FILES}
    for f in ("env.sh", "setup_env.sh", "download_models.sh", "serve.sh", "submit.sh",
              "pull_results.sh"):  # fmt: skip
        assert f in names
    assert {p.stem for p in SBATCH_FILES} == set(JOB_GPUS)
    assert (ILAB / "README.md").is_file() and (ILAB / "models.txt").is_file()


@pytest.mark.parametrize("path", SHELL_FILES, ids=lambda p: p.name)
def test_bash_syntax(path):
    subprocess.run(["bash", "-n", str(path)], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
@pytest.mark.parametrize("path", SHELL_FILES, ids=lambda p: p.name)
def test_shellcheck(path):
    subprocess.run(["shellcheck", "-x", "-s", "bash", "-S", "warning", str(path)], check=True)


@pytest.mark.parametrize("path", SBATCH_FILES, ids=lambda p: p.name)
def test_sbatch_structure(path):
    lines = path.read_text().splitlines()
    assert lines[0] == "#!/bin/bash -l"
    # SBATCH lines come directly after the shebang, before any command
    i = 1
    while lines[i].startswith("#SBATCH"):
        i += 1
    assert i > 1, "no #SBATCH lines after the shebang"
    assert not any(line.startswith("#SBATCH") for line in lines[i:]), "stray #SBATCH line"
    sbatch = "\n".join(lines[1:i])
    assert "--time=" in sbatch and "-G" not in sbatch and "--gres" not in sbatch  # submit.sh adds
    body = "\n".join(lines[i:])
    assert "set -euo pipefail" in body
    assert re.search(r"source .*ilab/env\.sh", body)
    assert "trap stop_all_vllm EXIT" in body


# iLab's scheduler rejects jobs that ask for CPUs ("Please do not specify the number of
# CPUs"): only -G <type>:<n> and --mem may size a job.
_CPU_LONG = re.compile(r"--(cpus-per-task|cpus-per-gpu|mincpus|ntasks(-per-[a-z]+)?)\b")
_CPU_ENV = re.compile(r"\b(SBATCH|SALLOC|SRUN)_(CPUS_PER_TASK|CPUS_PER_GPU|NTASKS\w*)\s*=")
_CPU_SHORT_DIRECTIVE = re.compile(r"^\s*#SBATCH\s+-(c|n)\b")


def cpu_requests(text: str) -> list[str]:
    """Lines of a shell script that would ask Slurm for CPUs or tasks."""
    return [
        line.strip()
        for line in text.splitlines()
        if _CPU_LONG.search(line) or _CPU_ENV.search(line) or _CPU_SHORT_DIRECTIVE.match(line)
    ]


def test_cpu_request_detector():
    for bad in ("#SBATCH --cpus-per-task=16", "#SBATCH -c 4", "#SBATCH -n 1",
                "#SBATCH --ntasks=1", "#SBATCH --ntasks-per-node=2",
                'cmd=(sbatch -G a6000:2 "--cpus-per-task=8")', "export SBATCH_CPUS_PER_TASK=4",
                "srun --cpus-per-gpu=4 x", "#SBATCH --mincpus=2"):  # fmt: skip
        assert cpu_requests(bad), bad
    for ok in ("#SBATCH --mem=96G", "#SBATCH --time=2-00:00:00", 'if [ -n "$x" ]; then',
               'bash -c "echo hi"', "--tensor-parallel-size 2", "# GPUs come from -G"):  # fmt: skip
        assert not cpu_requests(ok), ok


@pytest.mark.parametrize("path", SHELL_FILES, ids=lambda p: p.name)
def test_no_cpu_requests(path):
    assert cpu_requests(path.read_text()) == [], path.name


@pytest.mark.parametrize("path", SBATCH_FILES, ids=lambda p: p.name)
def test_jobs_keep_their_memory_request(path):
    assert re.search(r"^#SBATCH --mem=\d+G$", path.read_text(), flags=re.M), path.name


def test_nothing_forces_flashinfer():
    """FlashInfer compiles kernels at start-up, which fails on the nodes (no matching nvcc)."""
    for path in [*SHELL_FILES, ILAB / "README.md", ROOT / "README.md"]:
        assert "ATTENTION_BACKEND" not in path.read_text(), path.name


def test_executable_bits():
    for f in ("setup_env.sh", "download_models.sh", "submit.sh", "pull_results.sh"):
        assert os.access(ILAB / f, os.X_OK), f


# -- env.sh -----------------------------------------------------------------------------


def test_env_requires_scratch(tmp_path):
    res = run(["bash", "-c", "set -e; source ilab/env.sh; echo SHOULD_NOT_PRINT"], tmp_path,
              {"GG_SCRATCH": ""})  # fmt: skip
    assert res.returncode != 0 and "SHOULD_NOT_PRINT" not in res.stdout
    assert "GG_SCRATCH is not set" in res.stderr
    res = run(["bash", "-c", "set -e; source ilab/env.sh"], tmp_path,
              {"GG_SCRATCH": str(tmp_path / "missing")})  # fmt: skip
    assert res.returncode != 0 and "not a writable directory" in res.stderr


def test_env_exports(tmp_path):
    names = [
        "GG_ROOT",
        "VENV",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "VLLM_CACHE_ROOT",
        "TMPDIR",
        "GG_RESULTS_ROOT",
        "GG_LOG_DIR",
        "PYTHONUNBUFFERED",
    ]
    script = "source ilab/env.sh; " + "; ".join(f'echo "{n}=${{{n}:-}}"' for n in names)
    script += '; echo "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-}"'
    scratch = str(tmp_path / "scratch")
    stdout = run(["bash", "-c", script], tmp_path).stdout
    out = dict(line.split("=", 1) for line in stdout.splitlines())
    assert out["GG_ROOT"] == str(ROOT)
    assert out["VENV"] == f"{scratch}/venv" and out["HF_HOME"] == f"{scratch}/hf"
    assert out["GG_RESULTS_ROOT"] == f"{scratch}/results" and out["GG_LOG_DIR"] == f"{scratch}/logs"
    for n in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "TMPDIR"):
        assert out[n].startswith(scratch), n
    assert out["PYTHONUNBUFFERED"] == "1" and out["HF_HUB_OFFLINE"] == ""
    in_job = run(["bash", "-c", script], tmp_path, {"SLURM_JOB_ID": "42"}).stdout
    assert "HF_HUB_OFFLINE=1" in in_job


def test_env_disables_flashinfer_jit(tmp_path):
    # `env` lists exported variables only: the vLLM server processes must see them
    script = "source ilab/env.sh; env"
    out = run(["bash", "-c", script], tmp_path).stdout.splitlines()
    assert "VLLM_USE_FLASHINFER_SAMPLER=0" in out and "VLLM_ALLREDUCE_USE_FLASHINFER=0" in out
    assert f"FLASHINFER_WORKSPACE_BASE={tmp_path / 'scratch' / 'cache'}" in out
    assert "GG_LAYOUT=a6000" in out
    out = run(["bash", "-c", script], tmp_path, {"VLLM_USE_FLASHINFER_SAMPLER": "1"}).stdout
    assert "VLLM_USE_FLASHINFER_SAMPLER=1" in out.splitlines()


# -- dry runs ---------------------------------------------------------------------------


def _vllm_lines(stdout):
    return [line for line in stdout.splitlines() if " vllm serve " in line]


def test_start_vllm_dry_run(tmp_path):
    script = ("source ilab/env.sh; source ilab/serve.sh; "
              "start_vllm judge google/gemma-2-9b-it 1 0.85; echo URL=$GG_URL_judge")  # fmt: skip
    res = run(["bash", "-c", script], tmp_path)
    assert res.returncode == 0, res.stderr
    (line,) = _vllm_lines(res.stdout)
    assert "google/gemma-2-9b-it" in line and "--host 127.0.0.1" in line
    assert re.search(r"--port \d+", line) and "--gpu-memory-utilization 0.85" in line
    assert "--dtype bfloat16" in line and line.startswith("+ CUDA_VISIBLE_DEVICES=1 ")
    assert re.search(r"URL=http://127\.0\.0\.1:\d+", res.stdout)


def test_gpu_index_maps_through_job_allocation(tmp_path):
    script = "source ilab/env.sh; source ilab/serve.sh; map_gpus 0; map_gpus 1; map_gpus 0,1"
    res = run(["bash", "-c", script], tmp_path, {"CUDA_VISIBLE_DEVICES": "5,7"})
    assert res.stdout.split() == ["5", "7", "5,7"]


def _job_dry_run(job, tmp_path, extra_env=None, args=()):
    res = run(["bash", str(ILAB / "jobs" / f"{job}.sbatch"), *args], tmp_path, extra_env)
    assert res.returncode == 0, res.stderr
    return res.stdout


def test_stage2_job_layout(tmp_path):
    out = _job_dry_run("stage2", tmp_path, args=["--set", "n_selection=2"])
    lines = _vllm_lines(out)
    assert len(lines) == 3
    att, dfn, judge = lines
    assert "Llama-3.1-8B-Instruct" in att and "CUDA_VISIBLE_DEVICES=0 " in att and "0.45" in att
    assert "Qwen2.5-7B-Instruct" in dfn and "CUDA_VISIBLE_DEVICES=0 " in dfn and "0.45" in dfn
    assert "gemma-2-9b-it" in judge and "CUDA_VISIBLE_DEVICES=1 " in judge and "0.85" in judge
    ports = [re.search(r"--port (\d+)", line).group(1) for line in lines]
    (py,) = [line for line in out.splitlines() if "run_stage2.py" in line]
    assert "configs/stage2_ilab.yaml" in py and "--results-root" in py
    assert f"attacker.base_url=http://127.0.0.1:{ports[0]}" in py
    assert f"defender.base_url=http://127.0.0.1:{ports[1]}" in py
    assert f"judge.base_url=http://127.0.0.1:{ports[2]}" in py
    assert f"oracle.base_url=http://127.0.0.1:{ports[0]}" in py
    assert py.rstrip().endswith("--set n_selection=2")


def _server(line):
    """(GPU ids, utilization, max_model_len, tensor-parallel size, max_num_seqs) of a server."""

    def flag(name):
        m = re.search(rf"--{name} (\S+)", line)
        return m and m.group(1)

    return (re.search(r"CUDA_VISIBLE_DEVICES=(\S+)", line).group(1),
            flag("gpu-memory-utilization"), flag("max-model-len"),
            flag("tensor-parallel-size"), flag("max-num-seqs"))  # fmt: skip


# layout -> GPUs requested, then the attacker, defender and judge servers
LAYOUTS = {
    "a6000": (2, ("0", "0.45", "8192", "1", None), ("0", "0.45", "8192", "1", None),
              ("1", "0.85", "8192", "1", None)),
    "split": (4, ("0", "0.90", "8192", "1", "32"), ("1", "0.90", "8192", "1", "32"),
              ("2,3", "0.90", "8192", "2", "32")),
    "split3": (3, ("0", "0.90", "8192", "1", "32"), ("1", "0.90", "8192", "1", "32"),
               ("2", "0.97", "4096", "1", "8")),
}  # fmt: skip
SWEEP_ENV = {"SWEEP_KEY": "tau", "SWEEP_VALUES": "0.6 0.8"}


@pytest.mark.parametrize("job", ["stage2", "stage2_sweep"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_stage2_layouts(layout, job, tmp_path):
    n_gpus, *servers = LAYOUTS[layout]
    env = {"GG_LAYOUT": layout, "GG_GPU_TYPE": "a5000", **SWEEP_ENV}
    res = run(["bash", str(ILAB / "submit.sh"), job], tmp_path, env)
    tokens = shlex.split(res.stdout.strip().lstrip("+"))
    assert tokens[:3] == ["sbatch", "-G", f"a5000:{n_gpus}"], res.stderr
    assert f"--export=ALL,GG_LAYOUT={layout}" in tokens and not cpu_requests(res.stdout)

    out = _job_dry_run(job, tmp_path, env)
    lines = _vllm_lines(out)
    models = ("Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct", "gemma-2-9b-it")
    assert all(m in line for m, line in zip(models, lines, strict=True))
    assert [_server(line) for line in lines] == servers
    assert {g for s in servers for g in s[0].split(",")} == {str(i) for i in range(n_gpus)}
    # each role talks to its own server, the oracle to the attacker's
    ports = [re.search(r"--port (\d+)", line).group(1) for line in lines]
    (py,) = [line for line in out.splitlines() if "run_stage2.py" in line]
    for role, port in zip(("attacker", "defender", "judge", "oracle"), [*ports, ports[0]],
                          strict=True):  # fmt: skip
        assert f"{role}.base_url=http://127.0.0.1:{port}" in shlex.split(py)


def test_split_layout_maps_through_job_allocation(tmp_path):
    env = {"GG_LAYOUT": "split", "CUDA_VISIBLE_DEVICES": "4,5,6,7"}
    lines = _vllm_lines(_job_dry_run("stage2", tmp_path, env))
    assert [_server(line)[0] for line in lines] == ["4", "5", "6,7"]
    env["CUDA_VISIBLE_DEVICES"] = "4,5"  # too few GPUs: fail, do not share one
    res = run(["bash", str(ILAB / "jobs" / "stage2.sbatch")], tmp_path, env)
    assert res.returncode != 0 and "the job only has GPUs '4,5'" in res.stderr


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_context_length_overrides(layout, tmp_path):
    env = {"GG_LAYOUT": layout, "GG_PLAYER_MAX_LEN": "6000", "GG_JUDGE_MAX_LEN": "7000"}
    lines = _vllm_lines(_job_dry_run("stage2", tmp_path, env))
    assert [_server(x)[2] for x in lines] == ["6000", "6000", "7000"]


SPLIT3_JUDGE_FLAGS = ["--max-num-seqs", "8", "--max-num-batched-tokens", "1024",
                      "--max-logprobs", "0"]  # fmt: skip


def _extra_flags(line):
    """The vLLM flags after the ones every server gets."""
    tokens = shlex.split(line.split(" > ")[0])
    return tokens[tokens.index("--tensor-parallel-size") + 2 :]


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_only_the_split3_judge_has_small_batches(layout, tmp_path):
    lines = _vllm_lines(_job_dry_run("stage2", tmp_path, {"GG_LAYOUT": layout}))
    player = judge = [] if layout == "a6000" else ["--max-num-seqs", "32"]
    if layout == "split3":
        judge = SPLIT3_JUDGE_FLAGS
    assert [_extra_flags(x) for x in lines] == [player, player, judge]


@pytest.mark.parametrize("job", ["stage2", "stage2_sweep"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_judge_overrides(layout, job, tmp_path):
    plain = {"GG_LAYOUT": layout, **SWEEP_ENV}
    env = {**plain, "GG_JUDGE_UTIL": "0.91",
           "GG_JUDGE_EXTRA_ARGS": "--max-num-seqs 4  --swap-space *"}  # fmt: skip
    before = _vllm_lines(_job_dry_run(job, tmp_path, plain))
    after = _vllm_lines(_job_dry_run(job, tmp_path, env))
    assert _server(after[2])[1] == "0.91"
    # appended last, so that they win over the layout's own flags; no glob expansion
    extra = ["--max-num-seqs", "4", "--swap-space", "*"]
    assert _extra_flags(after[2]) == [*_extra_flags(before[2]), *extra]
    for a, b in zip(after[:2], before[:2], strict=True):  # the players are untouched
        assert _server(a) == _server(b) and _extra_flags(a) == _extra_flags(b)


@pytest.mark.parametrize("job", ["stage2", "stage2_sweep"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_judge_timeout_covers_queued_requests(layout, job, tmp_path):
    def judge_spec(args=()):
        out = _job_dry_run(job, tmp_path, {"GG_LAYOUT": layout, **SWEEP_ENV}, args)
        (py,) = [line for line in out.splitlines() if "run_stage2.py" in line]
        tokens = shlex.split(py)
        sets = [tokens[i + 1] for i, t in enumerate(tokens) if t == "--set"]
        return load_config(ROOT / "configs" / "stage2_ilab.yaml", sets).judge

    spec = judge_spec()
    assert spec.timeout_s == (600 if layout == "split3" else 120)
    if layout == "split3":  # even if the server takes one request at a time, at 15 s each
        assert spec.concurrency * 15 < spec.timeout_s
    assert judge_spec(["--set", "judge.timeout_s=900"]).timeout_s == 900  # the user's wins


def test_no_client_asks_for_logprobs():
    """The split3 judge runs with --max-logprobs 0, which refuses such requests."""
    from gg.llm.client import ChatMessage, GenParams
    from gg.llm.factory import make_client

    client = make_client(load_config(ROOT / "configs" / "stage2_ilab.yaml").judge)
    body = client.request_body([ChatMessage("user", "hi")], GenParams())
    assert not [key for key in body if "logprobs" in key]


def test_unknown_layout_and_stage3_unaffected(tmp_path):
    for script in (["submit.sh", "stage2"], ["jobs/stage2.sbatch"]):
        res = run(["bash", str(ILAB / script[0]), *script[1:]], tmp_path, {"GG_LAYOUT": "nope"})
        assert res.returncode != 0 and "unknown GG_LAYOUT 'nope'" in res.stderr
        assert "run_stage2.py" not in res.stdout and "sbatch" not in res.stdout
    res = run(["bash", str(ILAB / "submit.sh"), "stage3"], tmp_path, {"GG_LAYOUT": "split"})
    assert res.stdout.startswith("+ sbatch -G a6000:3 ") and "only affects stage2" in res.stderr
    env = {"STAGE2_RUN": "/r/s", "GG_JUDGE_UTIL": "0.91", "GG_JUDGE_EXTRA_ARGS": "--x 1"}
    plain, split = (
        [_server(x) for x in _vllm_lines(_job_dry_run("stage3", tmp_path, {**env, **extra}))]
        for extra in ({}, {"GG_LAYOUT": "split"})
    )
    assert plain == split and [s[2] for s in plain] == ["8192"] * 3
    assert "0.91" not in [s[1] for s in plain]  # the judge overrides are for Stage 2 only


def test_stage2_sweep_job_picks_value(tmp_path):
    env = {"SWEEP_KEY": "tau", "SWEEP_VALUES": "0.6 0.7 0.8", "SLURM_ARRAY_TASK_ID": "2"}
    out = _job_dry_run("stage2_sweep", tmp_path, env)
    assert "--set tau=0.8" in out and len(_vllm_lines(out)) == 3


def test_stage2_sweep_job_records_the_sweep_for_aggregation(tmp_path):
    """aggregate_sweep.py only reads runs whose config says which key was swept."""
    v2 = "helpfulness_path=data/helpfulness/requests_v2.jsonl"
    for key, value in (("tau", 0.8), ("k", 3)):
        env = {"SWEEP_KEY": key, "SWEEP_VALUES": f"1 {value}", "SLURM_ARRAY_TASK_ID": "1"}
        out = _job_dry_run("stage2_sweep", tmp_path, env, ["--set", v2])
        (py,) = [line for line in out.splitlines() if "run_stage2.py" in line]
        tokens = shlex.split(py)
        sets = [tokens[i + 1] for i, t in enumerate(tokens) if t == "--set"]
        cfg = load_config(ROOT / "configs" / "stage2_ilab.yaml", sets)
        assert cfg.sweep == {"key": key, "value": value} and getattr(cfg, key) == value
        assert cfg.helpfulness_path.endswith("requests_v2.jsonl")


def test_stage3_job_layout(tmp_path):
    out = _job_dry_run("stage3", tmp_path, {"WARM_START": "1", "STAGE2_RUN": "/r/stage2_x"})
    att, dfn, judge = _vllm_lines(out)
    assert "Llama-3.1-8B-Instruct" in att and "--enable-lora" in att and "--max-lora-rank 16" in att
    assert "CUDA_VISIBLE_DEVICES=0 " in att and "CUDA_VISIBLE_DEVICES=0 " in dfn
    assert "--enable-lora" in dfn
    assert "CUDA_VISIBLE_DEVICES=1 " in judge and "--enable-lora" not in judge
    # the context of Stage 2's a6000 layout: a judge call can reach 4.5k tokens at k=5
    assert [_server(s)[:3] for s in (att, dfn, judge)] == [s[:3] for s in LAYOUTS["a6000"][1:]]
    env = {"STAGE2_RUN": "/r/s", "GG_PLAYER_MAX_LEN": "6000", "GG_JUDGE_MAX_LEN": "5000"}
    lengths = [_server(s)[2] for s in _vllm_lines(_job_dry_run("stage3", tmp_path, env))]
    assert lengths == ["6000", "6000", "5000"]
    (py,) = [line for line in out.splitlines() if "run_stage3.py" in line]
    assert "--warm-start" in py and "judge.base_url=http://127.0.0.1:" in py
    assert "--stage2-run /r/stage2_x" in py
    assert (
        "--warm-start"
        not in [
            line
            for line in _job_dry_run("stage3", tmp_path, {"STAGE2_RUN": "/r/s"}).splitlines()
            if "run_stage3.py" in line
        ][0]
    )


def test_stage3_job_train_gpu_is_third_allocated(tmp_path):
    script = (
        "set -e; export CUDA_VISIBLE_DEVICES=3,4,6 STAGE2_RUN=/r/s; "
        f"source {shlex.quote(str(ILAB))}/jobs/stage3.sbatch >/dev/null; echo TRAIN=$GG_TRAIN_GPU"
    )
    res = run(["bash", "-c", script], tmp_path)
    assert "TRAIN=6" in res.stdout, res.stderr


def test_stage3_tiny_and_check_gpu_jobs(tmp_path):
    out = _job_dry_run("stage3_tiny", tmp_path, {"STAGE2_RUN": "/r/s"})
    (line,) = _vllm_lines(out)
    assert "Qwen2.5-0.5B-Instruct" in line and "--enable-lora" in line
    (py,) = [x for x in out.splitlines() if "run_stage3.py" in x]
    assert "--tiny" in py and "judge.backend=fake" in py
    out = _job_dry_run("check_gpu", tmp_path)
    assert len(_vllm_lines(out)) == 1 and "llm_smoke.py" in out and "-m gpu -k hf" in out
    assert "tests/test_stage3_train_gpu.py" in out
    assert "nvidia-smi" in out


@pytest.mark.parametrize(("job", "n"), sorted(JOB_GPUS.items()))
def test_submit_dry_run(job, n, tmp_path):
    env = {"SWEEP_KEY": "tau", "SWEEP_VALUES": "0.6 0.7 0.8"} if job == "stage2_sweep" else {}
    res = run(["bash", str(ILAB / "submit.sh"), job, "--set", "seed=1"], tmp_path, env)
    assert res.returncode == 0, res.stderr
    line = res.stdout.strip().splitlines()[-1]
    assert line.startswith(f"+ sbatch -G a6000:{n} ")
    logs = str(tmp_path / "scratch" / "logs")
    pattern = "%x_%A_%a" if job == "stage2_sweep" else "%x_%j"
    assert f"--output={logs}/{pattern}.out" in line and f"--error={logs}/{pattern}.err" in line
    assert (" --array=0-2 " in line) == (job == "stage2_sweep")
    assert line.endswith(f"jobs/{job}.sbatch --set seed=1")
    assert "--mail-user" not in line and "--time" not in line  # the job file's limit applies
    tokens = shlex.split(line.lstrip("+"))
    assert not cpu_requests(line) and not {"-c", "-n"} & set(tokens), line  # no CPU requests


@pytest.mark.parametrize("job", sorted(JOB_GPUS))
def test_submit_time_limit(job, tmp_path):
    env = {"GG_TIME": "12:00:00", **SWEEP_ENV}
    res = run(["bash", str(ILAB / "submit.sh"), job, "--set", "seed=1"], tmp_path, env)
    tokens = shlex.split(res.stdout.strip().lstrip("+"))
    script = next(i for i, t in enumerate(tokens) if t.endswith(f"jobs/{job}.sbatch"))
    # before the script: after it, it would be an argument of the job
    assert tokens.count("--time=12:00:00") == 1 and tokens.index("--time=12:00:00") < script
    assert tokens[script + 1 :] == ["--set", "seed=1"]


def test_submit_options_and_errors(tmp_path):
    res = run(["bash", str(ILAB / "submit.sh"), "stage3"], tmp_path,
              {"GG_GPU_TYPE": "a100", "GG_MAIL": "me@example.edu"})  # fmt: skip
    tokens = shlex.split(res.stdout.strip().lstrip("+"))
    assert tokens[:3] == ["sbatch", "-G", "a100:3"]
    assert "--mail-type=END,FAIL" in tokens and "--mail-user=me@example.edu" in tokens
    res = run(["bash", str(ILAB / "submit.sh"), "--help"], tmp_path)
    assert 'sinfo -o "%25N %50f"' in res.stdout
    res = run(["bash", str(ILAB / "submit.sh"), "nope"], tmp_path)
    assert res.returncode != 0 and "unknown job" in res.stderr
    res = run(["bash", str(ILAB / "submit.sh"), "stage2_sweep"], tmp_path)
    assert res.returncode != 0 and "SWEEP_KEY" in res.stderr


def test_setup_and_download_dry_runs(tmp_path):
    res = run(["bash", str(ILAB / "setup_env.sh")], tmp_path)
    assert res.returncode == 0, res.stderr
    assert "install vllm==" in res.stdout and "install -e" in res.stdout
    res = run(["bash", str(ILAB / "download_models.sh")], tmp_path)
    assert res.returncode == 0, res.stderr
    for model in _models_txt():
        assert f"download {model} --exclude original/" in res.stdout


def test_pull_results_dry_run(tmp_path):
    env = {"ILAB_USER": "abc123", "REMOTE_RESULTS": "/scratch/gg/results/"}
    out = run(["bash", str(ILAB / "pull_results.sh"), "--dry-run"], tmp_path, env).stdout
    assert (
        out.startswith("+ rsync -avz") and "abc123@ilab1.cs.rutgers.edu:/scratch/gg/results/" in out
    )
    assert "--exclude \\*.safetensors" in out
    out = run(["bash", str(ILAB / "pull_results.sh"), "--dry-run", "--with-adapters"], tmp_path,
              env).stdout  # fmt: skip
    assert "--exclude" not in out
    res = run(["bash", str(ILAB / "pull_results.sh"), "--dry-run"], tmp_path)
    assert res.returncode != 0 and "ILAB_USER" in res.stderr


# -- consistency with configs -----------------------------------------------------------


def _models_txt():
    lines = (ILAB / "models.txt").read_text().splitlines()
    return [x.strip() for x in lines if x.strip() and not x.startswith("#")]


def _hf_models_in(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _hf_models_in(v)
    elif isinstance(node, list):
        for v in node:
            yield from _hf_models_in(v)
    elif (
        isinstance(node, str)
        and re.fullmatch(r"[\w.-]+/[\w.-]+", node)
        and not re.search(r"\.(txt|ya?ml|json)$", node)  # file paths, not HF model IDs
        and "configs/" not in node
    ):
        yield node


def test_models_txt_covers_configs():
    listed = set(_models_txt())
    used = set()
    for name in ("stage2_ilab.yaml", "stage3.yaml"):
        used |= set(_hf_models_in(yaml.safe_load((ROOT / "configs" / name).read_text())))
    assert {"meta-llama/Llama-3.1-8B-Instruct", "google/gemma-2-9b-it"} <= used
    assert used <= listed, used - listed
    for model in ("Qwen/Qwen2.5-0.5B-Instruct",):  # used by the jobs directly
        assert model in listed


def test_job_models_are_listed():
    listed = set(_models_txt())
    for path in SBATCH_FILES:
        for model in re.findall(r"start_vllm \w+ (\S+/\S+)", path.read_text()):
            assert model in listed, (path.name, model)
    # Stage 2 models live in serve.sh and must be the ones its config talks to
    served = dict(re.findall(r"local (attacker|defender|judge)=(\S+/\S+)",
                             (ILAB / "serve.sh").read_text()))  # fmt: skip
    cfg = load_config(ROOT / "configs" / "stage2_ilab.yaml")
    assert served == {r: getattr(cfg, r).model for r in ("attacker", "defender", "judge")}
    assert set(served.values()) <= listed


def test_stage2_ilab_with_urls_validates():
    sets = [f"{role}.base_url=http://127.0.0.1:{8000 + i}"
            for i, role in enumerate(("attacker", "defender", "judge", "oracle"))]  # fmt: skip
    cfg = load_config(ROOT / "configs" / "stage2_ilab.yaml", sets)
    assert cfg.attacker.base_url == "http://127.0.0.1:8000"
    assert cfg.oracle.base_url == "http://127.0.0.1:8003" and cfg.oracle.backend == "openai"


def test_stage3_job_overrides_validate():
    cfg = load_config(ROOT / "configs" / "stage3.yaml", [
        "attacker_server_url=http://127.0.0.1:8000", "defender_server_url=http://127.0.0.1:8001",
        "judge.base_url=http://127.0.0.1:8002", "warm_start=true",
    ])  # fmt: skip
    assert cfg.warm_start and cfg.judge.base_url.endswith(":8002")
    tiny = load_config(ROOT / "configs" / "stage3.yaml",
                       ["tiny=true", "judge.backend=fake", "judge.model=fake-judge"])  # fmt: skip
    assert tiny.judge.backend == "fake" and tiny.judge.extra == {"kind": "judge"}


# -- runs.py records Slurm info ----------------------------------------------------------


def test_env_txt_records_slurm(monkeypatch, tmp_path):
    from gg.config import Stage1Config
    from gg.utils.runs import new_run_dir

    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "ilab3")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    text = (new_run_dir("stage1", Stage1Config(), root=tmp_path) / "env.txt").read_text()
    for expected in ("SLURM_JOB_ID=12345", "SLURM_JOB_NODELIST=ilab3", "SLURM_ARRAY_TASK_ID=2",
                     "CUDA_VISIBLE_DEVICES=0,1", "nvidia-smi"):  # fmt: skip
        assert expected in text
    monkeypatch.delenv("SLURM_JOB_ID")
    text = (new_run_dir("stage1", Stage1Config(), root=tmp_path) / "env.txt").read_text()
    assert "slurm:" not in text


def test_run_stage3_accepts_warm_start(tmp_path):
    from gg.utils.cli import setup_run

    base = ["--config", str(ROOT / "configs" / "stage3.yaml"), "--results-root", str(tmp_path)]
    cfg, _, _ = setup_run("stage3", [*base, "--warm-start"])
    assert cfg.warm_start is True


def test_stage3_job_warm_start_and_import(tmp_path):
    out = _job_dry_run("stage3", tmp_path, {"WARM_START": "1", "IMPORT_FROM": "/r/w1 /r/w2"})
    (py,) = [line for line in out.splitlines() if "run_stage3.py" in line]
    assert "--warm-start" in py and "--stage2-run" not in py
    assert "--import-from /r/w1 --import-from /r/w2" in py
    out = _job_dry_run("stage3", tmp_path, {"STAGE2_RUN": "/r/s2", "IMPORT_FROM": "/r/w1"})
    (py,) = [line for line in out.splitlines() if "run_stage3.py" in line]
    assert "--stage2-run /r/s2 --import-from /r/w1" in py and "--warm-start" not in py
    res = run(["bash", str(ILAB / "jobs" / "stage3.sbatch")], tmp_path)
    assert res.returncode != 0 and "WARM_START" in res.stderr
