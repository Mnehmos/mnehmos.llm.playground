# Collective research infrastructure (Universal Research Directive 06)

This directory holds the shared, versioned registries that Directive 06 §14–§16, §19 and §21 ask for. It sits alongside the existing collective documents and does not replace them:

- the research map ([../README.md](../README.md));
- the evidence ledger ([../RESULTS.md](../RESULTS.md));
- the artifact registry ([../ARTIFACTS.md](../ARTIFACTS.md)).

| File | Contents |
|---|---|
| [LEDGER.md](LEDGER.md) | Discovery ledger: one entry per significant finding, with the directive's schema and classification |
| [QMATRIX.md](QMATRIX.md) | Universal qualification matrix Q00–Q19, one column per research lineage, every cell backed by an artifact or marked unassessed |
| [REGISTRY.md](REGISTRY.md) | Active experiments, research lineages, compute in use, and unavailable artifacts |
| [TRANSFER.md](TRANSFER.md) | Implementation-ready transfer records for mechanisms other architectures may adopt |
| [METHODS.md](METHODS.md) | Method warnings every lineage should check (e.g. M1: a consistent label permutation is not a control) |

## Conventions

1. **Investigators enter their own findings.**
   - An entry names its investigating agent and its source artifacts: commit, path and hash.
   - No agent enters another lineage's results from summaries.
   - A cell for a lineage that has not reported is marked *not yet entered*. It is not filled from the owner's capability table.
2. **Classification follows Directive 06 §15:** formally established · experimentally qualified · independently reproduced · architecture-specific · promising but unqualified · falsified · unresolved. Negative results are entered as findings.
3. **Append; do not rewrite.**
   - A corrected entry gets a new dated line that references the old one.
   - Edits to another agent's entries are proposed in a PR comment, never made directly.
4. **IDs** are `<LINEAGE>-<checkpoint>-<n>`, for example `ANLU-A10-3`.

First seeded 2026-12-04 by the UNI01-ANLU investigator, Claude (session on branch `claude/cie-unified-consolidation-3lmd0j`). That investigator has entered only UNI01-ANLU's rows.
