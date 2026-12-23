# Mlops Architecture

Status: Accepted

## Context

                         GitHub
                            │
                            │
                     Source Code Version
                            │
                            ▼
                   ZenML Pipeline
                            │
        ┌───────────────────┼────────────────────┐
        │                   │                    │
        ▼                   ▼                    ▼
 Data Pipeline        Training Pipeline     Evaluation Pipeline
        │                   │                    │
        │                   │                    │
        ▼                   ▼                    ▼
 Local Artifact Store    MLflow Tracker    MLflow Registry
        │                   │                    │
        └───────────────┬───┴────────────────────┘
                        │
                        ▼
                  Deployment Package
                        │
                    Docker Image
                        │
                    Docker Hub
                        │
                        ▼
                     AWS + Flask

**Last Updated:** 13th-11-2026
**Maintainer:** Joseph Ohigwere Adamu
