# guardrail-game (`gg`)

Game-theoretic evaluation of LLM guardrails against secret-extraction attacks.

```bash
make install            # creates .venv with Python 3.11 and installs gg[dev]
make test lint
.venv/bin/python scripts/run_stage1.py --config configs/stage1.yaml --seed 0 --set tau=0.7
```

Each run writes `results/<stage>_<timestamp>/` containing `config.yaml`, `git_commit.txt`,
`env.txt` and `run.log`. Full documentation will be added later.
