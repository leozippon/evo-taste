# Blind exposures

Model outputs that exist on blind material outside a recorded opening. The [ledger](blind-ledger.md) records openings; this file records everything else.

## Open-task blind families

None. Until the opening of 19 December 2026 that the ledger records, no model had been run on a blind family or shown one of its problem statements, and their code was written and tested with the families' own reference programs only. That opening was the one the protocol allows, made after the harvest manifest of `long-1` was committed and pushed. The blind families are now spent: a later run cannot use them as blind. Three replications of that run's wide baseline were evaluated on them afterwards under a ledger row of their own, which verifies nothing.

## The second vault of single-answer items, retired unopened

Rounds 1 and 2 kept a second blind vault of single-answer items. It was never opened, and it left the repository on 5 December 2026 together with the single-answer environment; its definition is kept under the tag `before-cleanup-2026-12-05`. While it existed, model outputs came to exist on 88 of its roughly 17,400 real-data items or on copies of them: questions that early Round 1 pilots had answered before a re-deal moved them into the vault, near-copies inside the first vault, and four items sampled by a Round 2 smoke census before de-duplication was rebuilt. No model was trained on any of them. Had the vault been opened, every result would have been reported with and without those items.
