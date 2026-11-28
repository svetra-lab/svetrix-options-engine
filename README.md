# svetrix-options-engine

Options mathematics for the Svetrix research project: pricing, Greeks, implied volatility, volatility surfaces, payoff and stress, expiry arithmetic. **Pure functions, no I/O.**

- **Status:** Phase 1 skeleton. The mathematics is built in Phase 3.
- **Zone:** owner-only write. Strategy research (`svetrix-strategy-lab`) and the runtime (`svetrix-core`) import it as a pinned release, so a strategy cannot alter the pricing that judges it.
- **Specification:** `svetrix-docs/repository-specifications/svetrix-options-engine.md` in the owner's documentation vault (Quant-Journal).
- **Licence:** MIT, see [LICENSE](LICENSE). The repository is private (owner decision), so the licence matters only if it is ever shared.

## Repository rules
This repository is private (owner decision, 2026-11-28), but the rules below stay in force in case it is ever shared. It must never contain secrets, tokens, account details, real P&L, or recorded market or broker data. A local pre-commit hook (`.githooks/`, enabled by `scripts/setup-dev.sh`) enforces this.

## Development
See [DEVELOPMENT.md](DEVELOPMENT.md).
