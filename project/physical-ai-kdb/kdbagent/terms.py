"""The ontology terms the agent may use, read from the Term pages in the kDB.

The model names conditions with words ("LIBERO-Spatial", "Franka", "teleoperation"); rows must hold
Term IRIs. Terms maps a label or alt label to its IRI, per group, so a word the ontology does not
know is caught and sent back to the model instead of being written. Terms are read from the pages,
so a term you add with `okf-seed kdb --spec` is picked up without changing this code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from kdb_tools.validate import normalize_name

# Which IRI folders feed which field. Collection and roles span datasets and vla-datasets.
GROUPS = {
    "task": ("robotics", "tasks"),
    "benchmark": ("robotics", "benchmarks"),
    "embodiment": ("robotics", "embodiments"),
    "perturbation": ("robotics", "perturbations"),
    "model_class": ("robotics", "models"),
    "collection": (("datasets", "vla-datasets"), "collection"),
    "role": (("datasets", "vla-datasets"), "roles"),
}


@dataclass
class Term:
    iri: str
    label: str
    alt_labels: list[str] = field(default_factory=list)


@dataclass
class Terms:
    by_group: dict[str, list[Term]]

    @classmethod
    def load(cls, root: Path) -> "Terms":
        found: dict[str, list[Term]] = {g: [] for g in GROUPS}
        for page in sorted((Path(root) / "ontology").rglob("*.md")):
            text = page.read_text(encoding="utf-8")
            if not text.startswith("---"):
                continue
            front = yaml.safe_load(text.split("---", 2)[1]) or {}
            iri, label = front.get("iri"), front.get("pref_label")
            if not iri or not label:
                continue
            parts = iri.rstrip("/").split("/")  # https: '' kdb.aegean.ai <onto> <group> <slug>
            if len(parts) < 6:
                continue
            onto, group = parts[3], parts[4]
            for name, (ontos, grp) in GROUPS.items():
                ontos = (ontos,) if isinstance(ontos, str) else ontos
                if onto in ontos and group == grp:
                    found[name].append(Term(iri, label, list(front.get("alt_labels") or [])))
        return cls(found)

    def labels(self, group: str) -> list[str]:
        return [t.label for t in self.by_group[group]]

    def iri(self, group: str, word: str | None) -> str | None:
        """The IRI a word names in a group, matched on the label or an alt label; None when unknown."""
        if not word:
            return None
        want = normalize_name(word)
        for t in self.by_group[group]:
            if want in {normalize_name(x) for x in [t.label, *t.alt_labels]}:
                return t.iri
        return None

    def label(self, iri: str | None) -> str:
        for terms in self.by_group.values():
            for t in terms:
                if t.iri == iri:
                    return t.label
        return iri or ""

    def menu(self) -> str:
        """The allowed words, one line per field, for the prompt."""
        return "\n".join(f"- {g}: " + "; ".join(self.labels(g)) for g in GROUPS)
