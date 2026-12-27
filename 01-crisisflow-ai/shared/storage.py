import hashlib
import json
import re
import sqlite3
from contextlib import closing
from time import monotonic_ns

import numpy as np

from shared.embeddings import cosine
from shared.schemas import Cache, Duplicate, Incident


def key_for(report, provider, model, settings, prompt, schema):
    settings_data = settings.model_dump(exclude={"GROQ_API_KEY", "MAX_LIVE_REQUESTS"})
    profile = getattr(provider, "inference_profile", 1600)
    data = ["extract", report, provider.source, model, settings_data, prompt, schema, profile]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def differences(left, right):
    fields = ("reported_locations", "reported_datetime", "affected_people_count",
              "disaster_type", "road_accessibility", "electricity_availability",
              "infrastructure_damage", "medical_requirements", "evacuation_requirements",
              "reported_resource_requirements", "uncertainties", "missing_information")
    conflicts, matches = [], []
    for field in fields:
        a, b = getattr(left, field), getattr(right, field)
        if a != b:
            conflicts.append(field)
        elif a not in (None, [], "unknown"):
            matches.append(field)
    return conflicts, matches


def rejection(old, new):
    for label, pattern in (
        ("quantities or dates", r"\d+"),
        ("negation", r"\b(?:no|not|never|without|none)\b|ഇല്ല|അല്ല"),
    ):
        if re.findall(pattern, old.lower()) != re.findall(pattern, new.lower()):
            return "different " + label
    return "material equivalence unproven"


class Store:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS incidents (
                id TEXT PRIMARY KEY, report TEXT NOT NULL, cache_key TEXT,
                result TEXT NOT NULL, embedding_model TEXT, vector BLOB,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("CREATE INDEX IF NOT EXISTS cache_lookup ON incidents(cache_key)")
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                incident_id TEXT PRIMARY KEY REFERENCES incidents(id),
                status TEXT NOT NULL, notes TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_failures (
                category TEXT NOT NULL, model TEXT NOT NULL, elapsed_ms REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

    def records(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT i.report, i.result, i.created_at,
                coalesce(r.status, 'pending'), coalesce(r.notes, '')
                FROM incidents i LEFT JOIN reviews r ON i.id=r.incident_id
                ORDER BY i.rowid DESC""")
            return [{"report": report, "result": Incident.model_validate_json(result),
                     "created": created, "review": status, "notes": notes}
                    for report, result, created, status, notes in rows]

    def review(self, incident_id, status, notes):
        if status not in {"pending", "reviewed", "needs_correction"} or len(notes) > 2000:
            raise ValueError("Invalid review")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("""INSERT INTO reviews VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(incident_id) DO UPDATE SET status=excluded.status,
                notes=excluded.notes, updated_at=CURRENT_TIMESTAMP""",
                       (str(incident_id), status, notes))

    def record_failure(self, category, model, elapsed_ms):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO provider_failures(category, model, elapsed_ms) VALUES(?,?,?)",
                       (category, model, elapsed_ms))

    def failures(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("""SELECT category, model, elapsed_ms, created_at
                FROM provider_failures ORDER BY rowid DESC""").fetchall()

    def lookup(self, report, key, identity, vector, settings, bypass):
        start = monotonic_ns()
        cache = Cache(hit="bypass" if bypass else "miss")
        cached = None
        neighbors = []
        with closing(sqlite3.connect(self.path)) as db:
            if not bypass:
                row = db.execute("SELECT result FROM incidents WHERE cache_key=? AND report=? LIMIT 1",
                                 (key, report)).fetchone()
                if row:
                    cached = Incident.model_validate_json(row[0])
                    cache.hit = "exact"
                    cache.source_id = cached.metadata.incident_id
                    cache.reason = "compatible normalized report"
            if vector is not None:
                rows = db.execute("SELECT report,result,vector FROM incidents WHERE embedding_model=?",
                                  (identity,))
                for old, result, blob in rows:
                    prior = np.frombuffer(blob, dtype="<f4")
                    if prior.shape != vector.shape:
                        continue
                    score = cosine(prior, vector)
                    if score < min(settings.DUPLICATE_THRESHOLD, settings.SEMANTIC_THRESHOLD):
                        continue
                    candidate = Incident.model_validate_json(result)
                    reason = rejection(old, report)
                    if score >= settings.DUPLICATE_THRESHOLD:
                        neighbors.append((score, candidate, reason))
                    if (cache.hit == "miss" and old != report and score >= settings.SEMANTIC_THRESHOLD
                            and score > (cache.similarity or -1)):
                        cache.source_id = candidate.metadata.incident_id
                        cache.similarity = score
                        cache.reason = reason
        cache.lookup_ms = (monotonic_ns() - start) / 1e6
        return cached, cache, neighbors

    def save(self, report, result, key, vector, neighbors):
        meta = result.metadata
        for score, candidate, reason in neighbors:
            conflicts, matches = differences(candidate.extraction, result.extraction)
            if (not conflicts and reason == "material equivalence unproven"
                    and candidate.metadata.processing_status == meta.processing_status == "success"):
                meta.duplicates.append(Duplicate(
                    incident_id=candidate.metadata.incident_id, similarity=score,
                    matching_facts=matches,
                ))
            elif conflicts and meta.cache.source_id == candidate.metadata.incident_id and meta.cache.hit == "miss":
                detail = "different " + ", ".join(conflicts)
                meta.cache.reason = detail if reason == "material equivalence unproven" else reason + "; " + detail
        meta.duplicate_count = len(meta.duplicates)
        if meta.cache.hit != "miss" or meta.processing_status != "success" or meta.fallback_used:
            key = None
        blob = None if vector is None else vector.astype("<f4").tobytes()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""INSERT INTO incidents(id, report, cache_key, result, embedding_model, vector)
                          VALUES(?,?,?,?,?,?)""",
                       (str(meta.incident_id), report, key, result.model_dump_json(),
                        meta.embedding_model, blob))
