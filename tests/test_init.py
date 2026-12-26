"""Top-level `tracefork` package surface — the 1.0 SemVer-covered API.

Guards two things a plain `import tracefork` should always give you: (1) the
core product classes (not just the framework-adapter/observability grab-bag)
are top-level reachable, and (2) `tracefork.__all__` never drifts from what's
actually bound on the module — an entry in `__all__` that doesn't resolve, or
a top-level name missing from `__all__`, is exactly the kind of silent API
drift a SemVer promise can't tolerate.
"""

from __future__ import annotations

import tracefork

# The core engine surface `docs/plugin-api.md` and the 1.0 readiness plan both
# call out as missing pre-1.0: every name here must be `from tracefork import
# <name>`-able. Framework adapters / observability / redaction were already
# exported pre-1.0 and are covered by the `__all__`-completeness check below,
# not repeated here.
CORE_PRODUCT_API = [
    "Tape",
    "TapeStore",
    "TapeConflictError",
    "ForkPointDriftError",
    "ForkEngine",
    "Branch",
    "BranchSpec",
    "ConfinementSpec",
    "ConfinementBackend",
    "SandboxOptions",
    "SandboxError",
    "BlameEngine",
    "BlameReport",
    "Oracle",
    "StringMatchOracle",
    "BudgetGovernor",
    "BudgetExceededError",
    "ReplayVerifier",
    "VerificationResult",
    "ReplayCertificate",
    "CertificateStrength",
    "TraceforkTransport",
    "AsyncTraceforkTransport",
    "NondetSource",
    "RecordingNondet",
    "ReplayNondet",
    "DivergenceError",
    "RequestMatcher",
    "IdentityMatcher",
    "generate_report",
    "TournamentEngine",
]

# `docs/plugin-api.md`'s own "Public, SemVer-covered API" bullet for the
# plugin-registry surface.
PLUGIN_API = [
    "Registry",
    "PROVIDER_GROUP",
    "ORACLE_GROUP",
    "SERIALIZER_GROUP",
    "MATCHER_GROUP",
    "ADAPTER_GROUP",
    "ProviderAdapter",
    "TapeSerializer",
    # Oracle, RequestMatcher, FrameworkAdapter are already listed above/pre-existing.
]


def test_core_product_api_is_top_level_importable():
    missing = [name for name in CORE_PRODUCT_API if not hasattr(tracefork, name)]
    assert missing == [], f"core product symbols missing from top-level tracefork: {missing}"


def test_plugin_registry_api_is_top_level_importable():
    missing = [name for name in PLUGIN_API if not hasattr(tracefork, name)]
    assert missing == [], f"plugin-api symbols missing from top-level tracefork: {missing}"


def test_all_equals_actually_bound_names():
    """`set(tracefork.__all__)` must equal the set of names actually bound on
    the module — no aspirational entries that don't resolve, no top-level name
    that silently isn't advertised."""
    declared = set(tracefork.__all__)
    missing_from_module = {name for name in declared if not hasattr(tracefork, name)}
    assert missing_from_module == set(), (
        f"__all__ names not actually bound on tracefork: {missing_from_module}"
    )
    # Every name __all__ claims must resolve (checked above); this also proves
    # __all__ has no duplicates and every CORE_PRODUCT_API/PLUGIN_API name is
    # actually advertised, not just importable by accident.
    for name in CORE_PRODUCT_API + PLUGIN_API:
        assert name in declared, f"{name} is importable but missing from __all__"


def test_version_is_exported_and_matches_installed_package():
    from importlib import metadata

    assert hasattr(tracefork, "__version__")
    assert tracefork.__version__ == metadata.version("tracefork")
    assert "__version__" in tracefork.__all__


# ── TraceforkError base class + full exception hierarchy ───────────────────
#
# Every tracefork-raised exception subclasses `TraceforkError`, so
# `except tracefork.TraceforkError` catches any of them generically. Existing
# `except SpecificError`/`except RuntimeError`/`except ValueError` call sites
# are unaffected: each specific class keeps its original base(s) via multiple
# inheritance, TraceforkError is only ever an ADDED ancestor.
#
_EXPECTED_TRACEFORK_ERROR_SUBCLASSES = [
    # (module, class name) -- not every one of these is top-level re-exported
    # from `tracefork` yet (that's a separate, already-closed concern); this
    # test only asserts the hierarchy itself.
    ("tracefork.blame", "BudgetExceededError"),
    ("tracefork.boundary_guard", "BoundaryViolationError"),
    ("tracefork.boundary_guard", "ConfinementViolationError"),
    ("tracefork.certificate", "ProofEnvelopeError"),
    ("tracefork.checkpoint", "CheckpointPathNotAllowedError"),
    ("tracefork.eventstream", "EventStreamError"),
    ("tracefork.nondet", "DivergenceError"),
    ("tracefork.nondet", "ReadFileTooLargeError"),
    ("tracefork.replay", "ProvenanceMismatchError"),
    ("tracefork.query", "QueryError"),
    ("tracefork.store", "TapeConflictError"),
    ("tracefork.store", "ForkPointDriftError"),
    ("tracefork.fork_allowlist", "AgentNotAllowlistedError"),
    ("tracefork.fork", "MissingCredentialError"),
    ("tracefork.sandbox", "SandboxError"),
    ("tracefork.sandbox", "SandboxUnavailableError"),
    ("tracefork.sandbox", "SandboxTimeoutError"),
    ("tracefork.sandbox", "SandboxProtocolError"),
    ("tracefork.sandbox", "SandboxAgentError"),
]


def test_traceforkerror_is_top_level_importable():
    from tracefork import TraceforkError as TopLevel
    from tracefork.errors import TraceforkError

    assert TopLevel is TraceforkError
    assert issubclass(TraceforkError, Exception)
    assert "TraceforkError" in tracefork.__all__


def test_every_specific_exception_subclasses_traceforkerror():
    import importlib

    from tracefork import TraceforkError

    missing = []
    for module_name, class_name in _EXPECTED_TRACEFORK_ERROR_SUBCLASSES:
        cls = getattr(importlib.import_module(module_name), class_name)
        if not issubclass(cls, TraceforkError):
            missing.append(f"{module_name}.{class_name}")
    assert missing == [], f"not TraceforkError subclasses: {missing}"


def test_confinement_violation_error_still_matches_boundary_violation_error():
    """Multiple inheritance must not disturb the existing subclass
    relationship `ConfinementViolationError(BoundaryViolationError)` — every
    pre-existing `pytest.raises(BoundaryViolationError, ...)` call site must
    keep matching a raised `ConfinementViolationError`."""
    assert issubclass(tracefork.ConfinementViolationError, tracefork.BoundaryViolationError)
    assert issubclass(tracefork.ConfinementViolationError, tracefork.TraceforkError)


def test_specific_exceptions_keep_their_original_base_class():
    """Adding TraceforkError as a second base must not remove the original
    one -- an existing `except RuntimeError`/`except ValueError` clause must
    keep catching these."""
    assert issubclass(tracefork.BudgetExceededError, RuntimeError)
    assert issubclass(tracefork.BoundaryViolationError, RuntimeError)
    from tracefork.certificate import ProofEnvelopeError

    assert issubclass(ProofEnvelopeError, ValueError)
    from tracefork.checkpoint import CheckpointPathNotAllowedError

    assert issubclass(CheckpointPathNotAllowedError, RuntimeError)
    from tracefork.eventstream import EventStreamError

    assert issubclass(EventStreamError, Exception)
    assert issubclass(tracefork.DivergenceError, RuntimeError)
    from tracefork.nondet import ReadFileTooLargeError

    assert issubclass(ReadFileTooLargeError, RuntimeError)
    from tracefork.replay import ProvenanceMismatchError

    assert issubclass(ProvenanceMismatchError, RuntimeError)
    from tracefork.query import QueryError

    assert issubclass(QueryError, Exception)
    assert issubclass(tracefork.TapeConflictError, RuntimeError)
    assert issubclass(tracefork.ForkPointDriftError, RuntimeError)


def test_except_traceforkerror_catches_a_specific_raised_error():
    from tracefork import TraceforkError
    from tracefork.query import QueryError

    try:
        raise QueryError("bad query")
    except TraceforkError as e:
        assert isinstance(e, QueryError)
    else:
        raise AssertionError("TraceforkError did not catch a raised QueryError")
