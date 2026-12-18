"""Identity, Registry, persistence.

The registry is the persistent store of people across all sessions. People
are codes, never names: P### professor, S### student, U### unknown role.
A code is permanent: it does not change if the role is learned later, and
it is never reissued after a merge.

All vectors in one registry must come from the same encoder.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Literal, Mapping, get_args

import numpy as np

from voicereg.extract import l2_normalise

Role = Literal["professor", "student", "unknown"]

CODE = re.compile(r"^[PSU]\d{3,}$")
PREFIX: dict[str, str] = {"professor": "P", "student": "S", "unknown": "U"}
FORMAT_VERSION = 1


@dataclass(eq=False)
class Identity:
    code: str  # "P001" / "S014" / "U007", never a name
    role: Role
    centroids: list[np.ndarray] = field(repr=False)  # several, not one; unit norm
    sessions_seen: list[str]
    modules: set[str]

    def __post_init__(self) -> None:
        if not CODE.fullmatch(self.code):
            raise ValueError("identity code must look like P001, S014 or U007")  # may be a name
        if self.role not in get_args(Role):
            raise ValueError(f"{self.code}: unknown role")

    def similarity(self, vec: np.ndarray) -> float:
        """Cosine similarity of a unit vector to this person: the MAX over
        centroids. One person recorded on different days moves in embedding
        space, and an average of those days can lie close to none of them."""
        return float(max(c @ vec for c in self.centroids))


class Registry:
    def __init__(self) -> None:
        self._identities: dict[str, Identity] = {}
        self.merged_into: dict[str, str] = {}  # retired code -> surviving code

    def __len__(self) -> int:
        return len(self._identities)

    def __iter__(self) -> Iterator[Identity]:
        return iter(self._identities.values())

    def __contains__(self, code: str) -> bool:
        return code in self._identities

    def get(self, code: str) -> Identity:
        if code in self.merged_into:
            raise KeyError(f"{code} was merged into {self.merged_into[code]}")
        if code not in self._identities:
            raise KeyError("no identity with that code")
        return self._identities[code]

    def query(self, vec: np.ndarray,
              candidates: Iterable[Identity] | None = None) -> tuple[Identity | None, float]:
        """Most similar identity and its score, searching `candidates` or
        everyone. (None, -inf) if there is nobody to compare with."""
        vec = self._unit(vec)
        best: Identity | None = None
        best_score = float("-inf")
        for identity in self if candidates is None else candidates:
            score = identity.similarity(vec)
            if score > best_score:
                best, best_score = identity, score
        return best, best_score

    def add(self, vec: np.ndarray, session_id: str, module_id: str | None,
            role: Role = "unknown") -> Identity:
        """Create a new identity with the next free code for its role."""
        if role not in PREFIX:
            raise ValueError(f"role must be one of {get_args(Role)}")
        identity = Identity(self._next_code(role), role, [self._unit(vec)], [session_id],
                            set() if module_id is None else {module_id})
        self._identities[identity.code] = identity
        return identity

    def update(self, code: str, vec: np.ndarray, session_id: str | None = None,
               module_id: str | None = None) -> None:
        """Append a centroid, and note where it was heard if given."""
        identity = self.get(code)
        identity.centroids.append(self._unit(vec))
        if session_id is not None and session_id not in identity.sessions_seen:
            identity.sessions_seen.append(session_id)
        if module_id is not None:
            identity.modules.add(module_id)

    def cohort_for(self, module_id: str) -> list[Identity]:
        """Identities already heard in this module."""
        return [i for i in self if module_id in i.modules]

    def merge(self, code_a: str, code_b: str) -> None:
        """Repair a fragmentation: fold `code_b` into `code_a`, retiring b.

        Sharing a session is allowed, because clustering can split one
        person into two voices within a session.
        """
        a, b = self.get(code_a), self.get(code_b)
        if a is b:
            raise ValueError(f"cannot merge {code_a} with itself")
        if "unknown" not in (a.role, b.role) and a.role != b.role:
            raise ValueError(f"{code_a} is a {a.role} but {code_b} is a {b.role}")
        if a.role == "unknown":
            a.role = b.role
        a.centroids += b.centroids
        a.sessions_seen += [s for s in b.sessions_seen if s not in a.sessions_seen]
        a.modules |= b.modules
        del self._identities[code_b]
        for retired, survivor in self.merged_into.items():
            if survivor == code_b:
                self.merged_into[retired] = code_a
        self.merged_into[code_b] = code_a

    def scoring_view(self, session_modules: Mapping[str, str]) -> Registry:
        """What was heard in these sessions only, to score a subset of a walk.

        `session_modules` maps each kept session to its module. Identities
        heard in none of them are left out; the rest keep their code and
        role, with only these sessions and their modules. The view has NO
        CENTROIDS, so nothing can be matched against it.
        """
        view = Registry()
        for i in self:
            kept = [s for s in i.sessions_seen if s in session_modules]
            if kept:
                view._identities[i.code] = Identity(i.code, i.role, [], kept,
                                                    {session_modules[s] for s in kept})
        view.merged_into = dict(self.merged_into)
        return view

    def _next_code(self, role: Role) -> str:
        prefix = PREFIX[role]
        used = [int(c[1:]) for c in (*self._identities, *self.merged_into) if c[0] == prefix]
        return f"{prefix}{max(used, default=0) + 1:03d}"

    def _unit(self, vec: np.ndarray) -> np.ndarray:
        """Validated unit-norm copy."""
        vec = np.asarray(vec)
        if vec.ndim != 1:
            raise ValueError(f"expected a single vector, got shape {vec.shape}")
        existing = next(iter(self), None)
        if existing is not None and existing.centroids[0].shape != vec.shape:
            raise ValueError(
                f"vector has {vec.size} dimensions, registry has {existing.centroids[0].size}; "
                "do not mix encoders in one registry"
            )
        return l2_normalise(vec[None])[0]

    # ----------------------------------------------------------------------
    # Persistence: <path> is JSON, the vectors sit next to it as .npz
    # ----------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        vectors = [c for i in self for c in i.centroids]
        matrix = np.stack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)
        doc = {
            "format": FORMAT_VERSION,
            "vectors_sha256": _digest(matrix),
            "identities": [
                {"code": i.code, "role": i.role, "n_centroids": len(i.centroids),
                 "sessions_seen": i.sessions_seen, "modules": sorted(i.modules)}
                for i in self
            ],
            "merged_into": self.merged_into,
        }
        npz = _vectors_path(path)
        npz_tmp, json_tmp = (p.with_name(p.name + ".partial") for p in (npz, path))
        with npz_tmp.open("wb") as f:
            np.savez(f, centroids=matrix)
        json_tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        npz_tmp.replace(npz)
        json_tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Registry:
        path = Path(path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("format") != FORMAT_VERSION:
            raise ValueError(f"{path.name}: unsupported registry format")
        with _vectors_path(path).open("rb") as f, np.load(f, allow_pickle=False) as z:
            matrix = z["centroids"]
        # The two files are written separately; never pair vectors with the
        # wrong people if one is stale.
        if _digest(matrix) != doc["vectors_sha256"]:
            raise ValueError(f"{path.name} and its .npz do not belong together")
        registry = cls()
        row = 0
        for e in doc["identities"]:
            n = e["n_centroids"]
            registry._identities[e["code"]] = Identity(
                e["code"], e["role"], [v.copy() for v in matrix[row:row + n]],
                list(e["sessions_seen"]), set(e["modules"]),
            )
            row += n
        registry.merged_into = dict(doc["merged_into"])
        return registry


def _vectors_path(path: Path) -> Path:
    if path.suffix != ".json":
        raise ValueError("registry path must end in .json")
    return path.with_suffix(".npz")


def _digest(matrix: np.ndarray) -> str:
    return hashlib.sha256(str(matrix.shape).encode() + matrix.tobytes()).hexdigest()
