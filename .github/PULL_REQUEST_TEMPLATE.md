## Summary

<!-- What does this PR do? -->

## Checklist

- [ ] I have read the relevant contributing guide ([CONTRIBUTING.md](https://github.com/allenai/vla-evaluation-harness/blob/main/CONTRIBUTING.md) or [leaderboard/CONTRIBUTING.md](https://github.com/allenai/vla-evaluation-harness/blob/main/leaderboard/CONTRIBUTING.md))

**Code changes:**
- [ ] `make check` passes (ruff + ty)
- [ ] `make test` passes (pytest)
- [ ] Smoke-tested affected configs (if benchmarks, model servers, or Docker were changed)
- [ ] I have updated relevant documentation (if applicable)

Smoke test commands run:
```
(paste the commands you ran here, e.g. vla-eval test -c configs/model_servers/cogact.yaml)
```

**Leaderboard data changes:**
- [ ] `uv run --group leaderboard pytest leaderboard/tests` passes and `uv run leaderboard/scripts/build.py` builds

<!-- Delete whichever section doesn't apply to your PR. -->
