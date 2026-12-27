---
title: AetherKernel Demo
emoji: ⚡
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# AetherKernel Public Docker Space

Interactive FastAPI + KùzuDB Code Property Graph + Tree-sitter AST Security Gate + Governance Runtime demo.

- Runs completely CPU-only on Hugging Face Spaces free `cpu-basic` tier (`PORT=7860`, `AETHER_DEMO_MODE=true`).
- Protected `/v1/*` endpoints remain fail-closed (no default API key); set `AETHER_API_KEY` as a Space Secret if you want authenticated `/v1/*` calls enabled.
- Source repository: https://github.com/Rajsurya-r/Atherkernel
