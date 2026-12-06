"""Artifact integrity: proving the model you load is the model you trained.

## Why this module exists

`joblib.load()` is `pickle.load()` underneath, and unpickling is not
*reading data* — it is *executing a program*. A pickle stream contains
opcodes, one of which (`REDUCE`) calls an arbitrary callable the stream
itself names. So a `.joblib` file is executable code wearing a data
extension, and `joblib.load(attacker_controlled_file)` is remote code
execution, not a mis-prediction.

That reframes the midterm question. "Can an attack weaken the model?"
has a sharper form: *an attacker who can write to the artifact directory
does not need to weaken anything — they replace the model, and loading
it runs their code.* No adversarial-example theory required.

## What this module does, and what it cannot do

Each vertical's trained artifacts are sealed by a SHA-256 manifest. The
manifest is checked before any unpickling happens, and a mismatch raises
`IntegrityError` instead of loading. That is the whole mechanism; the
interesting part is *where the manifest lives*.

A manifest sitting next to the files it describes stops nothing: an
attacker who rewrites `lgbm_base.joblib` rewrites `manifest.sha256` in
the same breath and the check passes. Integrity checking only has force
when the expected digest comes from somewhere the attacker cannot write.

So the manifest lives **outside** the artifact directory, at
`<artifacts>.sha256` — and `.gitignore` excludes
`worksync/verticals/*/model/artifacts/` but *not* that file. The digests
are therefore under version control while the binaries are not. The
trust anchor is git: tampering with an artifact makes the check fail,
and tampering with the manifest to match shows up as a tracked diff in
code review. The attacker has to beat both, and the second one has a
human in it.

Be clear about the residual risk when defending this: an attacker with
commit access defeats it. Content integrity is not authentication. The
honest claim is "silent substitution is impossible and tampering leaves
evidence", not "the model cannot be replaced".
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

#: Read in chunks so a large artifact is not pulled into memory whole.
_CHUNK = 1 << 20

#: What gets sealed. `.joblib` because unpickling it executes code, and
#: `.json` because the sidecar files are load-bearing, not documentation:
#: `feature_bounds.json` decides when an input is rejected as
#: out-of-distribution, so an attacker who could widen those bounds would
#: silence the input guard without touching a single model weight. Sealing
#: only the binaries would protect the model and leave its safety rails
#: writable.
SEALED_SUFFIXES: tuple[str, ...] = (".joblib", ".json")


def _is_sealable(path: Path) -> bool:
    """One predicate for "this file belongs in the manifest".

    Used by both the builder and the verifier, because when they disagree
    the verifier reports files the builder refused to seal and the error is
    indistinguishable from real tampering. The `._*` exclusion covers macOS
    AppleDouble sidecars, which the exFAT project drive regenerates
    constantly and which are gitignored — not something to seal, and not
    something to raise an integrity alarm about either.
    """
    return path.is_file() and path.suffix in SEALED_SUFFIXES and not path.name.startswith("._")


class IntegrityError(RuntimeError):
    """A sealed artifact failed verification.

    Deliberately *not* a subclass of anything the application catches
    broadly. An integrity failure must stop the run — degrading to "load
    it anyway and log a warning" would make the whole mechanism
    decorative, which is the usual way this control dies in practice.
    """


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_path_for(directory: Path) -> Path:
    """`.../model/artifacts/` -> `.../model/artifacts.sha256`.

    Outside the directory on purpose — see the module docstring. If you
    ever "tidy up" by moving this inside `artifacts/`, the control stops
    working while continuing to look like it works.
    """
    return directory.parent / f"{directory.name}.sha256"


def build_manifest(directory: Path, suffixes: tuple[str, ...] = SEALED_SUFFIXES) -> dict[str, str]:
    """Digest every artifact in `directory`, newest state as found on disk.

    Only files with the given suffixes are sealed, and the walk is
    non-recursive and sorted so the manifest is deterministic — a
    manifest whose line order depended on filesystem iteration order
    would produce meaningless git diffs on every retrain.
    """
    return {
        path.name: sha256_file(path)
        for path in sorted(directory.iterdir())
        if _is_sealable(path) and path.suffix in suffixes
    }


def write_manifest(directory: Path, suffixes: tuple[str, ...] = SEALED_SUFFIXES) -> Path:
    """Seal `directory`. Called by each vertical's `train.py` as its last
    step, so a retrain that changes the model necessarily changes a
    version-controlled file."""
    entries = build_manifest(directory, suffixes)
    if not entries:
        raise IntegrityError(f"nothing to seal in {directory} — refusing to write an empty manifest")
    target = manifest_path_for(directory)
    body = "".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items()))
    target.write_text(body, encoding="utf-8")
    return target


def read_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        if not name or len(digest) != 64:
            raise IntegrityError(f"{path}:{lineno}: malformed manifest line: {line!r}")
        entries[name] = digest
    if not entries:
        raise IntegrityError(f"{path}: manifest is empty")
    return entries


def verify_directory(directory: Path) -> str:
    """Verify every sealed file, and return the manifest's own digest.

    The return value is the point of the function as much as the check
    is: it is a single short string identifying *this exact set of
    model binaries*, which `AuditEntry` records so a decision can later
    be tied to the artifacts that actually produced it.

    Three distinct failures are reported separately, because they mean
    different things operationally: a missing manifest means the model
    was never sealed (usually: trained before this module existed), a
    missing file means an incomplete deploy, and a digest mismatch means
    the bytes changed.
    """
    manifest = manifest_path_for(directory)
    if not manifest.exists():
        raise IntegrityError(
            f"{directory} is not sealed: no manifest at {manifest}. "
            f"Run the vertical's train.py, or `python -m worksync.tools.seal_artifacts`, "
            f"to seal the artifacts already on disk."
        )

    expected = read_manifest(manifest)
    problems: list[str] = []
    for name, want in sorted(expected.items()):
        path = directory / name
        if not path.exists():
            problems.append(f"  {name}: sealed in the manifest but missing from disk")
            continue
        got = sha256_file(path)
        if got != want:
            problems.append(f"  {name}: expected {want[:16]}…, found {got[:16]}…")

    # An *extra* unsealed artifact is also a finding: it is how a substituted
    # file would arrive if a loader could be talked into reading a different
    # filename. Reported rather than ignored, because "the manifest matched"
    # should mean "the directory is as sealed", not "the files I happened to
    # ask about are as sealed".
    for path in sorted(directory.iterdir()):
        if _is_sealable(path) and path.name not in expected:
            problems.append(f"  {path.name}: present on disk but not sealed in the manifest")

    if problems:
        raise IntegrityError(
            f"artifact integrity check failed for {directory}\n"
            + "\n".join(problems)
            + f"\n\nRefusing to unpickle these files. joblib.load executes code, so a "
            f"changed artifact is a code-execution risk, not just a stale model. "
            f"If you retrained deliberately, re-seal and commit {manifest.name}."
        )

    return sha256_file(manifest)


class SealedArtifacts:
    """Verify-then-load wrapper around an artifact directory.

    Exists so that verification cannot be *forgotten*. The alternative
    shape — a `verify()` helper that callers are supposed to call before
    `joblib.load` — fails the first time someone adds a fourth artifact
    and loads it directly. Here the only way to get an object out is
    through `load()`, and `__init__` has already verified.

    Verification happens once per construction rather than per load:
    re-hashing on every `load()` would still leave a window between the
    check and the read, and the models are loaded once at startup.
    """

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.manifest_digest = verify_directory(self.directory)
        self._sealed = set(read_manifest(manifest_path_for(self.directory)))

    def load(self, filename: str) -> Any:
        if filename not in self._sealed:
            raise IntegrityError(
                f"{filename} is not sealed in {manifest_path_for(self.directory).name}; "
                f"refusing to unpickle it"
            )
        import joblib  # local import: keeps core/ importable without the ML stack

        return joblib.load(self.directory / filename)

    def __repr__(self) -> str:
        return f"SealedArtifacts({self.directory}, digest={self.manifest_digest[:12]}…)"
