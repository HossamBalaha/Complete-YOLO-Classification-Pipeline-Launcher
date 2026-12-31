# Contributing

## The one-step-one-script contract

Each pipeline stage lives in exactly one `Step_*.py` script with its arguments defined in `Args.py` and its helpers in
`utils/`. Keep that boundary: cross-step logic goes into `utils/`, never into another step's script.

## Before you submit

| Gate               | Command                               |
|--------------------|---------------------------------------|
| Syntax             | `python -m compileall -q .`           |
| Tests              | `python -m pytest tests/`             |
| Configuration      | `python scripts/VerifyConfig.py`      |
| Governance surface | `python .github/scripts/CheckRepo.py` |
| Model catalog      | `python Step_1_Train.py --listModels` |

## Code style

- Two-space indentation, `camelCase` variables, `CamelCase` functions/classes/dict keys, `if (condition):` parentheses,
  double-quoted strings, a descriptive comment above each statement or block ending with a period.
- No hard wrapping of code lines or configuration strings.

## Model catalog changes

Adding a generation means: extend `YOLO_CLASSIFICATION_MODEL_REGISTRY` in `utils/SimpleUtils.py`, extend
`ModelsToTest.json`, add the catalog tests in `tests/Test_Utils.py`, and update the tables in `README.md`,
`docs/configuration.md`, and `docs/index.md` in the same change.

## Changelog

Every user-visible change lands under the single dated release heading in `CHANGELOG.md`; no duplicate entries across
categories.
