# Contributing to yekong55/afd-plugin

Open project pull requests against **yekong55/afd-plugin → develop**.
Check the base repository and branch before submitting. GitHub may suggest the original upstream project.

## Prepare a change

1. Fork this repository or use an existing fork in the same network.
   In your clone, keep `origin` pointed at the fork you can push to.
2. Start from the current project branch, even if your fork only copied main.

   ```bash
   git fetch https://github.com/yekong55/afd-plugin.git develop
   git switch -c feature/short-description FETCH_HEAD
   # Edit, test and commit your changes.
   git push -u origin HEAD
   ```

3. Keep one feature or fix per PR. Link the companion PR or compatible commit
   in [yekong55/StepMesh](https://github.com/yekong55/StepMesh) for changes that span both repositories.
   State which side can be deployed first.
4. Copy the [PR checklist](.github/PULL_REQUEST_TEMPLATE.md) into the description if GitHub does not prefill it.
   Include exact commands, results and skipped checks. Redact credentials, internal addresses,
   private paths and logs containing user data. Keep model weights out of Git.

## CPU checks

Use the dependencies in the [CPU workflow](.github/workflows/stepmesh-cpu.yml).
Run from the repository root.

```bash
ruff check afd_plugin/connectors/gpu/stepmesh tests/unit/connectors/gpu/stepmesh
python -m pytest -rs tests/unit/connectors/gpu/stepmesh tests/unit/config/test_validation.py tests/unit/model_executor/models/test_glm53_moe.py tests/unit/model_executor/models/test_glm53_weights.py
```

For routing changes, check empty experts, uneven token counts and one or many experts per FFN rank. For scheduling changes, compare per-token outputs with eager execution and check buffer reuse across stages.
CPU tests cannot verify GPU communication. For GPU changes, report hardware,
software versions, topology, workload, reference and measured error or performance.
If hardware is unavailable, state what remains untested. A maintainer reviews the
exact commit before running it on shared hardware and checks GPU usage first.

Follow [AFD development guidelines](AGENTS.md) and the [connector guide](docs/gpu/STEPMESH_CONNECTOR_USER_GUIDE.md).

## Review and releases

- Ask @yekong55 for review. Push fixes to the same branch and resolve review threads.
  Review the latest diff, CPU results and any outstanding hardware risks before merging.
- Prefer squash for a single change. Keep independently portable commits separate.
- Keep `main` aligned with upstream. Test upstream updates on an integration branch
  before merging them into `develop`.
- For a vLLM backport, target the matching `release/vllm-X.Y` branch.
  Use `git cherry-pick -x` on a topic branch, link the original change and rerun the target tests.
