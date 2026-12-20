"""Frame index: every frame, detection, event and alert in SQLite, queryable
by time, zone, object and free text.

Two kinds of query:
* Exact: "show all truck events", "frames between 23:00 and 01:00 at the gate".
  Plain SQL with indexes on time and labels.
* Semantic: "anyone acting suspiciously near the fence". Each frame's
  description is embedded as a vector; the query is embedded the same way and
  frames are ranked by cosine similarity, after SQL has filtered by time/zone
  (hybrid search). Vectors sit in a BLOB column and are compared in numpy,
  which is plenty for thousands of frames. At fleet scale the same interface
  would sit on FAISS, pgvector or a vector database.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

from .memory import EntityMemory
from .models import Alert, Event, FrameRecord, Telemetry

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (frame_id INTEGER PRIMARY KEY, t TEXT, source TEXT, zone TEXT,
  lat REAL, lon REAL, alt REAL, heading REAL, battery REAL, wind REAL, drone_state TEXT,
  description TEXT, image_path TEXT);
CREATE TABLE IF NOT EXISTS detections (id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, t TEXT,
  zone TEXT, kind TEXT, label TEXT, category TEXT, vtype TEXT, role TEXT, color TEXT,
  entity_id TEXT, action TEXT, attrs TEXT);
CREATE TABLE IF NOT EXISTS telemetry (t TEXT, lat REAL, lon REAL, alt REAL, heading REAL,
  battery REAL, wind REAL, state TEXT);
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, t TEXT, type TEXT, zone TEXT,
  frame_id INTEGER, entity_id TEXT, label TEXT, message TEXT, details TEXT);
CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, t TEXT, rule_id TEXT,
  severity TEXT, category TEXT, zone TEXT, frame_id INTEGER, entity_id TEXT, label TEXT,
  message TEXT, recommendation TEXT, explanation TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS entities (entity_id TEXT PRIMARY KEY, kind TEXT, label TEXT, category TEXT,
  vtype TEXT, signature TEXT, first_seen TEXT, last_seen TEXT, visits INTEGER, whitelisted INTEGER,
  attrs TEXT, visit_log TEXT);
CREATE TABLE IF NOT EXISTS embeddings (frame_id INTEGER PRIMARY KEY, vec BLOB);
CREATE TABLE IF NOT EXISTS summaries (id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT, start TEXT,
  end TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_frames_t ON frames(t);
CREATE INDEX IF NOT EXISTS ix_det_t ON detections(t);
CREATE INDEX IF NOT EXISTS ix_det_label ON detections(label);
CREATE INDEX IF NOT EXISTS ix_det_kind ON detections(kind, category, vtype);
CREATE INDEX IF NOT EXISTS ix_events_t ON events(t);
CREATE INDEX IF NOT EXISTS ix_alerts_t ON alerts(t);
"""

SYNONYMS = {"people": "person", "persons": "person", "humans": "person", "human": "person",
            "men": "person", "intruders": "person", "trucks": "truck", "cars": "car", "vehicles": "vehicle",
            "pickups": "pickup", "dogs": "dog", "animals": "animal", "fires": "fire"}


def _iso(t: datetime | str | None) -> str | None:
    if t is None or t == "":
        return None
    return t.isoformat() if isinstance(t, datetime) else str(t)


def normalise_term(term: str) -> str:
    t = term.lower().strip()
    return SYNONYMS.get(t, t[:-1] if t.endswith("s") and len(t) > 3 and t not in ("bus",) else t)


class Embedder:
    """Sentence embeddings with fastembed (BAAI/bge-small-en-v1.5, ONNX, no torch).
    Falls back to TF-IDF if fastembed or the model download is unavailable, so
    the app never breaks; set DOCKWATCH_EMBEDDER=tfidf to force the fallback."""

    def __init__(self):
        self.name, self.model = "tfidf", None
        if os.environ.get("DOCKWATCH_EMBEDDER", "auto") != "tfidf":
            try:
                from fastembed import TextEmbedding
                self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
                self.name = "bge-small-en-v1.5"
            except Exception:  # noqa: BLE001 - any failure means fallback
                self.model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)


class FrameIndex:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._embedder: Embedder | None = None

    # ---------------- writing ----------------
    def reset(self) -> None:
        for tbl in ("frames", "detections", "telemetry", "events", "alerts", "entities", "embeddings",
                    "summaries", "meta"):
            self.db.execute(f"DELETE FROM {tbl}")
        self.db.commit()

    def add_frame(self, rec: FrameRecord) -> None:
        tl = rec.telemetry
        self.db.execute("INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (rec.frame_id, _iso(rec.t), rec.source, rec.zone, tl.lat, tl.lon, tl.alt_m,
                         tl.heading_deg, tl.battery_pct, tl.wind_mps, tl.state, rec.description, rec.image_path))
        self.db.executemany(
            "INSERT INTO detections (frame_id,t,zone,kind,label,category,vtype,role,color,entity_id,action,attrs)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(rec.frame_id, _iso(rec.t), rec.zone, d.kind, d.label, d.attrs.get("category"), d.attrs.get("vtype"),
              d.attrs.get("role"), d.attrs.get("color"), d.entity_id, d.action,
              json.dumps({k: v for k, v in d.attrs.items() if v})) for d in rec.detections])

    def add_telemetry(self, samples: list[Telemetry]) -> None:
        self.db.executemany("INSERT INTO telemetry VALUES (?,?,?,?,?,?,?,?)",
                            [(_iso(s.t), s.lat, s.lon, s.alt_m, s.heading_deg, s.battery_pct, s.wind_mps, s.state)
                             for s in samples])

    def add_events(self, events: list[Event]) -> None:
        self.db.executemany(
            "INSERT INTO events (t,type,zone,frame_id,entity_id,label,message,details) VALUES (?,?,?,?,?,?,?,?)",
            [(_iso(e.t), e.type, e.zone, e.frame_id, e.entity_id, e.label, e.message, json.dumps(e.details, default=str))
             for e in events])

    def add_alerts(self, alerts: list[Alert]) -> None:
        self.db.executemany(
            "INSERT INTO alerts (t,rule_id,severity,category,zone,frame_id,entity_id,label,message,recommendation,"
            "explanation,status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(_iso(a.t), a.rule_id, a.severity, a.category, a.zone, a.frame_id, a.entity_id, a.label, a.message,
              a.recommendation, a.explanation, a.status) for a in alerts])

    def save_entities(self, memory: EntityMemory) -> None:
        self.db.execute("DELETE FROM entities")
        rows = []
        for e in memory.entities.values():
            visits = [{"n": v.n, "start": _iso(v.start), "end": _iso(v.end), "zones": v.zones,
                       "sightings": v.sightings} for v in e.visits]
            rows.append((e.id, e.kind, e.label, e.attrs.get("category"), e.attrs.get("vtype"), e.signature,
                         _iso(e.first_seen), _iso(e.last_seen), len(e.visits), int(e.whitelisted),
                         json.dumps(e.attrs), json.dumps(visits)))
        self.db.executemany("INSERT INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def add_summary(self, scope: str, start, end, text: str) -> None:
        self.db.execute("INSERT INTO summaries (scope,start,end,text) VALUES (?,?,?,?)",
                        (scope, _iso(start), _iso(end), text))

    def set_meta(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value, default=str)))

    def get_meta(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def commit(self) -> None:
        self.db.commit()

    def build_embeddings(self) -> str:
        """Embed every frame description. Returns the embedder used."""
        emb = self.embedder
        if emb.model is None:
            self.set_meta("embedder", "tfidf")
            self.commit()
            return "tfidf"
        rows = self.db.execute("SELECT frame_id, description FROM frames ORDER BY frame_id").fetchall()
        texts = [r["description"] or "" for r in rows]
        vecs = emb.encode(texts) if texts else np.zeros((0, 384), np.float32)
        self.db.execute("DELETE FROM embeddings")
        self.db.executemany("INSERT INTO embeddings VALUES (?,?)",
                            [(r["frame_id"], v.tobytes()) for r, v in zip(rows, vecs)])
        self.set_meta("embedder", emb.name)
        self.commit()
        return emb.name

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    # ---------------- reading ----------------
    def _rows(self, sql: str, args: tuple = ()) -> list[dict]:
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    @staticmethod
    def _range(col: str, start, end, zone, zcol: str = "zone") -> tuple[str, list]:
        where, args = [], []
        if start:
            where.append(f"{col} >= ?"); args.append(_iso(start))
        if end:
            where.append(f"{col} <= ?"); args.append(_iso(end))
        if zone:
            where.append(f"{zcol} = ?"); args.append(zone)
        return (" AND ".join(where) if where else "1=1"), args

    def frames(self, start=None, end=None, zone=None, limit: int | None = None) -> list[dict]:
        w, a = self._range("t", start, end, zone)
        lim = f" LIMIT {int(limit)}" if limit else ""
        return self._rows(f"SELECT * FROM frames WHERE {w} ORDER BY t{lim}", tuple(a))

    def frame(self, frame_id: int) -> dict | None:
        rows = self._rows("SELECT * FROM frames WHERE frame_id=?", (frame_id,))
        return rows[0] if rows else None

    def detections_for(self, frame_id: int) -> list[dict]:
        return self._rows("SELECT * FROM detections WHERE frame_id=?", (frame_id,))

    def frames_with_object(self, term: str, start=None, end=None, zone=None, limit: int = 500) -> list[dict]:
        """Frames containing an object, matched on kind, category, type or label."""
        t = normalise_term(term)
        w, a = self._range("d.t", start, end, zone, "d.zone")
        sql = (f"SELECT f.frame_id, f.t, f.zone, f.description, group_concat(DISTINCT d.label) AS objects, "
               f"group_concat(DISTINCT d.entity_id) AS entities FROM detections d JOIN frames f USING(frame_id) "
               f"WHERE {w} AND (d.kind=? OR d.category=? OR d.vtype=? OR lower(d.label) LIKE ?) "
               f"GROUP BY f.frame_id ORDER BY f.t LIMIT {int(limit)}")
        return self._rows(sql, tuple(a + [t, t, t, f"%{t}%"]))

    def events(self, type: str | None = None, term: str | None = None, start=None, end=None, zone=None,
               limit: int = 500) -> list[dict]:
        w, a = self._range("ev.t", start, end, zone, "ev.zone")
        if type:
            w += " AND ev.type = ?"; a.append(type)
        if term:
            t = normalise_term(term)
            w += " AND (en.kind=? OR en.category=? OR en.vtype=? OR lower(ev.label) LIKE ?)"
            a += [t, t, t, f"%{t}%"]
        sql = (f"SELECT ev.* FROM events ev LEFT JOIN entities en ON ev.entity_id = en.entity_id "
               f"WHERE {w} ORDER BY ev.t, ev.id LIMIT {int(limit)}")
        return self._rows(sql, tuple(a))

    def alerts(self, severity: str | None = None, start=None, end=None, rule_id: str | None = None,
               category: str | None = None) -> list[dict]:
        w, a = self._range("t", start, end, None)
        for col, val in (("severity", severity), ("rule_id", rule_id), ("category", category)):
            if val:
                w += f" AND {col} = ?"; a.append(val)
        return self._rows(f"SELECT * FROM alerts WHERE {w} ORDER BY t, id", tuple(a))

    def update_alert_explanation(self, alert_id: int, text: str) -> None:
        self.db.execute("UPDATE alerts SET explanation=? WHERE id=?", (text, alert_id))
        self.db.commit()

    def entities(self, kind: str | None = None, term: str | None = None) -> list[dict]:
        w, a = "1=1", []
        if kind:
            w += " AND kind=?"; a.append(kind)
        if term:
            t = normalise_term(term)
            w += " AND (kind=? OR category=? OR vtype=? OR lower(label) LIKE ?)"
            a += [t, t, t, f"%{t}%"]
        rows = self._rows(f"SELECT * FROM entities WHERE {w} ORDER BY first_seen", tuple(a))
        for r in rows:
            r["visit_log"] = json.loads(r["visit_log"] or "[]")
        return rows

    def summaries(self, scope: str | None = None) -> list[dict]:
        if scope:
            return self._rows("SELECT * FROM summaries WHERE scope=? ORDER BY start", (scope,))
        return self._rows("SELECT * FROM summaries ORDER BY start")

    def telemetry(self) -> list[dict]:
        return self._rows("SELECT * FROM telemetry ORDER BY t")

    def semantic_search(self, query: str, k: int = 8, start=None, end=None, zone=None) -> list[dict]:
        """Hybrid search: SQL filters on time/zone, then rank by similarity."""
        cands = self.frames(start, end, zone)
        wants_empty = any(w in query.lower() for w in ("empty", "no activity", "nothing", "quiet", "clear"))
        if not wants_empty:  # do not waste the top results on "No activity" frames
            busy = {r["frame_id"] for r in self._rows("SELECT DISTINCT frame_id FROM detections WHERE kind != 'unknown'")}
            cands = [c for c in cands if c["frame_id"] in busy] or cands
        if not cands:
            return []
        stored = self.get_meta("embedder", "tfidf")
        if stored != "tfidf" and self.embedder.model is not None and self.embedder.name == stored:
            ids = [c["frame_id"] for c in cands]
            vec_rows = {r["frame_id"]: np.frombuffer(r["vec"], dtype=np.float32) for r in self._rows(
                f"SELECT frame_id, vec FROM embeddings WHERE frame_id IN ({','.join('?' * len(ids))})", tuple(ids))}
            q = self.embedder.encode([query])[0]
            scored = [(float(vec_rows[c["frame_id"]] @ q), c) for c in cands if c["frame_id"] in vec_rows]
            method = stored
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            texts = [c["description"] or "" for c in cands]
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(texts + [query])
            m = vec.transform(texts)
            qv = vec.transform([query])
            sims = (m @ qv.T).toarray().ravel()
            scored = list(zip(sims.tolist(), cands))
            method = "tfidf"
        scored.sort(key=lambda x: x[0], reverse=True)
        out, seen = [], {}
        for s, c in scored:          # collapse repeats of the same scene into one result
            if s <= 0:
                break
            key = (c["zone"], c["description"])
            if key in seen:
                seen[key]["repeats"] += 1
                continue
            row = {**c, "score": round(s, 3), "method": method, "repeats": 1}
            seen[key] = row
            out.append(row)
            if len(out) >= k:
                break
        return out

    def stats(self) -> dict:
        one = lambda sql: self.db.execute(sql).fetchone()[0]  # noqa: E731
        sev = {r["severity"]: r["n"] for r in self._rows("SELECT severity, count(*) n FROM alerts GROUP BY severity")}
        objs = self._rows("SELECT kind, label, count(DISTINCT frame_id) frames FROM detections "
                          "WHERE kind != 'unknown' GROUP BY kind, label ORDER BY frames DESC")
        return {
            "frames": one("SELECT count(*) FROM frames"),
            "detections": one("SELECT count(*) FROM detections"),
            "entities": one("SELECT count(*) FROM entities"),
            "events": one("SELECT count(*) FROM events"),
            "alerts": one("SELECT count(*) FROM alerts"),
            "alerts_by_severity": sev,
            "first_frame": one("SELECT min(t) FROM frames"),
            "last_frame": one("SELECT max(t) FROM frames"),
            "objects": objs,
        }
