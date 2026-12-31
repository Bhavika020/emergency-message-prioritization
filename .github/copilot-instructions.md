# Workspace Project Checklist

- [x] Clarify project requirements: Python ML package, TF-IDF baseline, optional RoBERTa.
- [x] Scaffold the project in `src/` layout with tests, config, notebook, and CI.
- [x] Customize modules to preserve the audited notebook's task and labels.
- [x] No extensions required for the package scaffold.
- [x] Compile and test: editable install and offline pytest suite completed.
- [x] No VS Code task or application launch is needed for this library project.
- [x] Document setup, dataset restrictions, commands, limitations, and audit findings.

## Project Guidance

- Keep dataset and model weights out of Git; do not publish or push without explicit user approval.
- Preserve the original notebook and distinguish its saved outputs from independently reproduced results.
- Keep tests offline; do not download HumAID or transformer weights during test runs.
- Use official train, validation, and test splits; select models on validation and reserve test for final evaluation.
- Treat model scores as decision support only, never as a sole basis for emergency response.
