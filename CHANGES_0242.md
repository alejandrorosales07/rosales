# Desktop 0.24.2

- Fix result-switch cleanup identified in the uploaded Windows access-violation log: render pause, batched data-before-auxiliary removal, detached owned layers, per-viewer ownership and idempotent release.
- Release the old participant before loading the next to reduce peak live scene memory. Block result controls throughout replacement.
- Keep completed verification independent of the viewer. A display error cannot mark successfully verified scientific output as failed.
- Reopen saved runs left in final verification after checking their exact old worker identity. Rotate the private verifier control/token; preserve a live other worker and all saved analysis stages.
- Apply the same cleanup to selected-tissue surface replacement; retain shared auxiliaries and unrelated user data.
- Add per-node cleanup diagnostics and user recovery instructions.
- Keep processing 0.24.0, the scientific outputs, label policy, model caches and feature set unchanged.

No Windows/OpenGL or new inference success is inferred from these engineering checks. See TESTING.md and records/release_0242.
