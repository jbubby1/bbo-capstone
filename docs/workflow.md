# Weekly Workflow

The optimization loop runs once per week. Each cycle goes from the latest portal returns through model fitting and cross-checks to a per-function submission that goes back to the portal.

```mermaid
flowchart TD
    A[Portal returns from previous round] --> B[Append to src/data.py]
    B --> C[Refit GP at seeds 42 and 123]
    C --> D[Compute UCB / PI / EI per function]
    B --> E[Refit RF + GB cross-checks]
    B --> F[Refit SVM region classifier]
    D --> G{Three-way agreement<br/>within distance 0.1?}
    G -->|High| H[Submit PI point]
    G -->|Medium| I[Tiebreak with SVM + feature importance]
    G -->|Low| J[Manual override:<br/>perturb current best<br/>in cross-check direction]
    E --> I
    E --> J
    F --> I
    F --> J
    I --> K[Submit per-function query]
    H --> K
    J --> K
    K --> L[Wait for next portal cycle]
    L --> A
```

The fan-out at the top reflects that GP, RF + GB, and SVM all consume the same observation table independently — they are not sequenced. The fan-in at the decision diamond reflects that the cross-check models only enter when the GP's three acquisitions disagree; on a function where UCB / PI / EI all converge within distance 0.1 the cross-checks are recorded but do not change the submission.
