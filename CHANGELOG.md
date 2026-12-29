# Changelog

## 0.2.0

Additive feature release. The existing `audit()` and `flags_from_scores()` APIs, their statistical calculations, numerical outputs and the result schema (`1.0`) are unchanged from `0.1.3`; the only difference in their output is `provenance.package_version`.

- Added `audit_profile()`, which returns exact point expectations of reach, repeat coverage (U2), repeat excess count (E) and flag pairs under independent fixed-count allocation within each stratum. It accepts several precomputed binary decisions, reports all entities and zero-based exposure groups, and uses two references: context only, and context by exposure group. It also reports the fraction of flagged cohort events in strata that admit reallocation (`movable_flag_fraction`). Ratios are blank when the expected count is at most 1e-10. No uncertainty intervals or hypothesis tests are returned.
- Added the offline command-line interface `python -m fp_persistence.profile_cli`, which writes `profile.csv`, `manifest.json` (configuration and input SHA-256) and a static `report.html`.
- Expectations are exactly zero for entities that cannot receive one (reach) or two (U2, E, pairs) flags, removing floating-point residue of order 1e-15; positive expectations are unaffected.
- `audit_profile()` accepts datetime columns or ISO 8601 strings in mixed forms (date only, with time, `Z` or UTC offsets); numeric epoch timestamps are rejected.
- New runtime dependency: SciPy (`>=1.14,<2`), used for `gammaln`.
- Supported dependencies remain NumPy 2.2.x and pandas 2.3.x on Python 3.10–3.13. pandas 3.x is not supported in this release: the 0.1.3 test suite already shows one validation-message difference under pandas 3.1.
- Added tests: exhaustive enumeration on fixed and seeded random designs, an exact rational-arithmetic reference for larger and extreme strata, conservation and additivity checks, timestamp parsing and CLI output tests. Two existing provenance tests now expect version `0.2.0`; their logic is unchanged.

## 0.1.3

Documentation and packaging metadata only. Statistical calculations, numerical outputs, the result schema (`1.0`) and the public API are unchanged from `0.1.2`; the only output difference is `provenance.package_version`.

- Clarified that persistence is a recurrence measure: the share of exposure-eligible entities with at least two false positives, relative to a fixed-count, context-conditioned reference. It is not a monotonic measure of overall false-positive concentration, intensity or severity. Added a worked counterexample and guidance to report the per-entity false-positive count distribution separately when concentration matters.
- Replaced "concentration" wording in the package description, quick-start text and example docstring.
- Replaced the deprecated `project.license` TOML table with the SPDX expression `Apache-2.0` and `license-files`; the build now requires `setuptools>=77`.
- Updated version references and the citation metadata (concept DOI).

## 0.1.2

Public-package hardening release (see the v0.1.2 GitHub release notes and https://doi.org/10.5281/zenodo.23304468).
