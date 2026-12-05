# Developer Guide

Status: Accepted

Quick technical setup guide for the **Student Performance Indicator** project.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Development Setup](#development-setup)

> For project architecture, structure details, components, and workflow information, see [architecture](architecture.md).

---

## Getting Started

> Find detailed getting started instructions at [setup](../setup.txt)
---

## Development Setup

### Developer installation

1. **Install pre commit hooks**

   ```bash
   pre-commit install --hook-type pre-push
   ```

2. **Set up zenml and mlflow**

   ```bash
   zenml init
   zenml --version
   docker run -it -d -p 8080:8080 --name zenml-server zenmldocker/zenml-server:[version]
   zenml login http://localhost:8080

   zenml stack describe
   zenml orchestrator register docker_orchestrator --flavor=local_docker
   
   # Integrate mlflow
   zenml integration export-requirements mlflow --output-file mlflow_reqs.txt

   # 2. Install them directly using pip
   pip install -r mlflow_reqs.txt

   # 3. Clean up the temporary requirements file
   Remove-Item mlflow_reqs.txt

   # Confirm mlflow has a checkmark
   zenml integration list

   # Register the experiment tracker, and model registry
   zenml experiment-tracker register mlflow_tracker --flavor=mlflow
   zenml model-registry register mlflow_registry --flavor=mlflow

# 1. Tell ZenML to store its config and local_stores directly inside your project folder
$env:ZENML_CONFIG_PATH = "C:\Users\user\Desktop\codes\student-performance-indicator\.zenml_config"

# 2. Re-initialize ZenML in this clean, non-sandboxed directory
zenml init

# 3. Re-register your MLflow components and stack in the new config directory
zenml experiment-tracker register mlflow_tracker --flavor=mlflow
zenml model-registry register mlflow_registry --flavor=mlflow

zenml stack register spi-stack `
    -o default `
    -a default `
    -e mlflow_tracker `
    -r mlflow_registry `
    --set
    
   ```

### Orchestration and design

- Use zenml automatic artifact management with steps returned values

> Get the [Mlops architecture](./007-mlops-architecture.md)

### Code Quality

- Follow PEP 8 style guidelines
- Use type hints on all function signatures (parameters and return types)
- Write Google-style docstrings (with `Args:` / `Returns:`) for public functions and classes
- Keep functions and classes focused and modular
- Use object-oriented programming as the programming paradigm to keep code clean and modular
- Use configuration-driven architecture to ensure reusability
- Write understandable logging at each stage to capture the process and ensure bug fix is less stressful

> Get the linting tools documentation at [code quality implementation](./003-code-quality-implementation.md)

### Coding Patterns

These patterns are established across the codebase — follow them when writing new code.

- **Module layout:** module docstring → `from __future__ import annotations` → stdlib → third-party → project imports → constants → classes/functions → `__all__` export list
- **Type hints:** add `from __future__ import annotations` in every module; use `X | Y` over `Union`, `X | None` over `Optional`
- **Paths:** always use `pathlib.Path`, never `os.path`; define `PROJECT_ROOT = Path(__file__).resolve().parents[N]` at module level
- **Config pattern:** frozen dataclasses with a `from_yaml()` classmethod that validates required fields via `ClassVar[frozenset]`
- **Component pattern:** `__init__` takes a config path, delegates parsing to the config dataclass (`self.config = MyConfig.from_yaml(path)`)
- **Structured logging:** use the project logger with keyword arguments — `logger.info("Loading data", path=str(p))`, not f-strings in the message
- **Error handling:** log with structured context first, then raise a specific exception (`ValueError`, `FileNotFoundError`, etc.) with a descriptive message; chain with `from` when wrapping lower-level errors
- **Naming:** `PascalCase` classes, `snake_case` functions, `_prefixed` private helpers, `UPPER_SNAKE_CASE` constants, `Config` suffix for config dataclasses
- **Exports:** end every module with an explicit `__all__` listing public names only

### Security

- Use Bandit to scan for common Python security vulnerabilities
- Use pip-audit to detect vulnerable dependency versions before release
- Fix security issues promptly and review findings before merging

> Get the security tools documentation at [security implementation](./004-security-implementation.md)

**Note:** Find ignored security vulns at [Ignored security vulns](./010-ignored-security-vulns.md)

### Testing

- Use pytest for unit and integration testing across the project
- Write clear tests for data processing, model logic, and regression prevention

> Get the testing tools documentation at [test implementation](./005-testing-implementation.md)

### Logging implementation

> Get the logging implementation doc at [Logging Implementation](./009-logging-implementation.md)

---

**Last Updated:** 13th-11-2026
**Maintainer:** Joseph Ohigwere Adamu
