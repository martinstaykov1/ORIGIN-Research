"""Memory systems: episodic, semantic, procedural and working memory.

Each store is small, inspectable and persistent.  Consolidation moves repeated
episodic evidence into semantic facts; belief revision lowers confidence when
contradicting evidence arrives.  Working memory is a bounded attention space.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import MemoryConfig

EMBED_DIM = 64


def embed_text(text: str) -> np.ndarray:
    """Deterministic hashed bag-of-words embedding (no learned parameters).

    Used for episodic retrieval; collisions are acceptable at this scale and
    the mapping is fully inspectable.
    """
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    for tok in text.lower().split():
        h = 0
        for ch in tok:
            h = (h * 131 + ord(ch)) % 1_000_003
        vec[h % EMBED_DIM] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


@dataclass
class Episode:
    t: int
    content: dict[str, Any]
    provenance: dict[str, Any]
    outcome: float = 0.0
    embedding: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"t": self.t, "content": self.content, "provenance": self.provenance,
                "outcome": self.outcome, "embedding": self.embedding}


class EpisodicMemory:
    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self.items: list[Episode] = []

    def add(self, content: dict[str, Any], provenance: dict[str, Any], t: int = 0,
            outcome: float = 0.0) -> Episode:
        text = json.dumps(content, sort_keys=True)
        ep = Episode(t=t, content=content, provenance=provenance, outcome=outcome,
                     embedding=embed_text(text).tolist())
        self.items.append(ep)
        if len(self.items) > self.cfg.episodic_capacity:
            self.items.pop(0)
        return ep

    def retrieve(self, query: str, k: int | None = None) -> list[Episode]:
        if not self.items:
            return []
        k = k or self.cfg.retrieval_k
        q = embed_text(query)
        scored = []
        for ep in self.items:
            v = np.asarray(ep.embedding, dtype=np.float32)
            scored.append((float(v @ q) + 0.1 * ep.outcome, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:k]]

    def to_dict(self) -> dict[str, Any]:
        return {"items": [e.to_dict() for e in self.items]}

    @classmethod
    def from_dict(cls, cfg: MemoryConfig, data: dict[str, Any]) -> "EpisodicMemory":
        mem = cls(cfg)
        for d in data.get("items", []):
            mem.items.append(Episode(**d))
        return mem


@dataclass
class Fact:
    subject: str
    relation: str
    obj: str
    confidence: float = 0.5
    support: int = 0
    contradictions: int = 0
    provenance: list[str] = field(default_factory=list)
    last_t: int = 0

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.obj)


class SemanticMemory:
    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self.facts: dict[tuple[str, str, str], Fact] = {}

    def observe(self, subject: str, relation: str, obj: str, t: int = 0,
                provenance: str = "", weight: float = 1.0) -> Fact:
        key = (subject, relation, obj)
        if key not in self.facts:
            self.facts[key] = Fact(subject, relation, obj)
        f = self.facts[key]
        f.support += 1
        f.confidence = min(0.99, f.confidence + 0.15 * weight)
        f.last_t = t
        if provenance:
            f.provenance.append(provenance)
            f.provenance = f.provenance[-16:]
        return f

    def contradict(self, subject: str, relation: str, obj: str, t: int = 0) -> None:
        """Belief revision: evidence against a fact lowers its confidence."""
        key = (subject, relation, obj)
        if key in self.facts:
            f = self.facts[key]
            f.contradictions += 1
            f.confidence = max(0.01, f.confidence * 0.35)
            f.last_t = t

    def query(self, subject: str | None = None, relation: str | None = None,
              min_conf: float = 0.0) -> list[Fact]:
        out = []
        for f in self.facts.values():
            if subject is not None and f.subject != subject:
                continue
            if relation is not None and f.relation != relation:
                continue
            if f.confidence < min_conf:
                continue
            out.append(f)
        out.sort(key=lambda f: f.confidence, reverse=True)
        return out

    def consolidate(self, episodes: Iterable[Episode], t: int = 0) -> int:
        """Move repeated (subject, relation, object) observations to semantic memory."""
        counts: dict[tuple[str, str, str], int] = {}
        for ep in episodes:
            obs = ep.content.get("observed_fact")
            if isinstance(obs, dict) and {"subject", "relation", "object"} <= set(obs):
                counts[(obs["subject"], obs["relation"], obs["object"])] = \
                    counts.get((obs["subject"], obs["relation"], obs["object"]), 0) + 1
        promoted = 0
        for (s, r, o), n in counts.items():
            if n >= self.cfg.consolidation_threshold:
                self.observe(s, r, o, t=t, provenance="consolidation", weight=0.5)
                promoted += 1
        return promoted

    def to_dict(self) -> dict[str, Any]:
        return {"facts": [vars(f) for f in self.facts.values()]}

    @classmethod
    def from_dict(cls, cfg: MemoryConfig, data: dict[str, Any]) -> "SemanticMemory":
        mem = cls(cfg)
        for d in data.get("facts", []):
            d = dict(d)
            d.pop("key", None)
            f = Fact(**{k: v for k, v in d.items() if k in Fact.__dataclass_fields__})
            mem.facts[f.key] = f
        return mem


@dataclass
class Skill:
    name: str
    steps: list[str]
    attempts: int = 0
    successes: int = 0
    last_t: int = 0

    @property
    def success_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0


class ProceduralMemory:
    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self.skills: dict[str, Skill] = {}

    def record_attempt(self, name: str, steps: list[str], success: bool, t: int = 0) -> Skill:
        sk = self.skills.get(name) or Skill(name=name, steps=list(steps))
        sk.attempts += 1
        sk.successes += int(success)
        sk.last_t = t
        if success:
            sk.steps = list(steps)
        self.skills[name] = sk
        return sk

    def best(self, name: str) -> Skill | None:
        return self.skills.get(name)

    def matching(self, prefix: str) -> list[Skill]:
        return sorted([s for s in self.skills.values() if s.name.startswith(prefix)],
                      key=lambda s: s.success_rate, reverse=True)

    def to_dict(self) -> dict[str, Any]:
        return {"skills": [vars(s) for s in self.skills.values()]}

    @classmethod
    def from_dict(cls, cfg: MemoryConfig, data: dict[str, Any]) -> "ProceduralMemory":
        mem = cls(cfg)
        for d in data.get("skills", []):
            s = Skill(**d)
            mem.skills[s.name] = s
        return mem


@dataclass
class WorkingItem:
    content: str
    salience: float = 1.0
    source: str = "observation"
    t: int = 0


class WorkingMemory:
    """Bounded attention workspace with softmax salience (capacity 7 +/- 2)."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self.items: list[WorkingItem] = []

    def add(self, content: str, salience: float = 1.0, source: str = "observation", t: int = 0) -> None:
        for item in self.items:
            if item.content == content:
                item.salience = min(5.0, item.salience + 0.5)
                item.t = t
                return
        self.items.append(WorkingItem(content, salience, source, t))
        self.items.sort(key=lambda i: i.salience, reverse=True)
        self.items = self.items[: self.cfg.working_capacity]

    def attend(self) -> list[tuple[str, float]]:
        if not self.items:
            return []
        s = np.array([i.salience for i in self.items], dtype=np.float64)
        p = np.exp(s - s.max())
        p /= p.sum()
        return [(i.content, float(w)) for i, w in zip(self.items, p)]

    def focus(self) -> str | None:
        attended = self.attend()
        return attended[0][0] if attended else None

    def clear(self) -> None:
        self.items.clear()

    def to_dict(self) -> dict[str, Any]:
        return {"items": [vars(i) for i in self.items]}

    @classmethod
    def from_dict(cls, cfg: MemoryConfig, data: dict[str, Any]) -> "WorkingMemory":
        mem = cls(cfg)
        mem.items = [WorkingItem(**d) for d in data.get("items", [])]
        return mem


class MemoryManager:
    """Coordinates the four memory systems and persistence."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self.episodic = EpisodicMemory(cfg)
        self.semantic = SemanticMemory(cfg)
        self.procedural = ProceduralMemory(cfg)
        self.working = WorkingMemory(cfg)
        self.clock = 0

    def tick(self) -> int:
        self.clock += 1
        return self.clock

    def record(self, content: dict[str, Any], provenance: dict[str, Any], outcome: float = 0.0) -> Episode:
        t = self.tick()
        ep = self.episodic.add(content, provenance, t=t, outcome=outcome)
        self.working.add(json.dumps(content, sort_keys=True)[:200], salience=1.0,
                         source="episode", t=t)
        return ep

    def consolidate(self) -> int:
        return self.semantic.consolidate(self.episodic.items[-64:], t=self.clock)

    def retrieve(self, query: str, k: int | None = None) -> dict[str, Any]:
        eps = self.episodic.retrieve(query, k)
        words = set(query.lower().split())
        facts = []
        for f in self.semantic.facts.values():
            if f.subject in words or f.obj in words or f.relation in words:
                facts.append(f)
        facts.sort(key=lambda f: f.confidence, reverse=True)
        return {"episodes": eps, "facts": facts[:8]}

    def save(self, path: str | Path) -> None:
        if not self.cfg.persist:
            return
        payload = {
            "episodic": self.episodic.to_dict(),
            "semantic": self.semantic.to_dict(),
            "procedural": self.procedural.to_dict(),
            "working": self.working.to_dict(),
            "clock": self.clock,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, cfg: MemoryConfig, path: str | Path) -> "MemoryManager":
        mgr = cls(cfg)
        p = Path(path)
        if not p.exists():
            return mgr
        data = json.loads(p.read_text(encoding="utf-8"))
        mgr.episodic = EpisodicMemory.from_dict(cfg, data.get("episodic", {}))
        mgr.semantic = SemanticMemory.from_dict(cfg, data.get("semantic", {}))
        mgr.procedural = ProceduralMemory.from_dict(cfg, data.get("procedural", {}))
        mgr.working = WorkingMemory.from_dict(cfg, data.get("working", {}))
        mgr.clock = data.get("clock", 0)
        return mgr
