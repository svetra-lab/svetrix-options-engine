# svetrix-options-engine

Options mathematics for the Svetrix research project: pricing, Greeks, implied volatility, volatility surfaces, payoff and stress, expiry arithmetic. **Pure functions, no I/O.**

- **Status:** Phase 1 skeleton. The mathematics is built in Phase 3.
- **Zone:** owner-only write. Strategy research (`svetrix-strategy-lab`) and the runtime (`svetrix-core`) import it as a pinned release, so a strategy cannot alter the pricing that judges it.
- **Specification:** `svetrix-docs/repository-specifications/svetrix-options-engine.md` in the owner's documentation vault (Quant-Journal).
- **Licence:** none granted. The code is public to read, and all rights are reserved until the owner chooses a licence.

## Public-repository rules
This repository is public. It must never contain secrets, tokens, account details, real P&L, or recorded market or broker data. A local pre-commit hook (`.githooks/`, enabled by `scripts/setup-dev.sh`) enforces this.

## Development
See [DEVELOPMENT.md](DEVELOPMENT.md).
