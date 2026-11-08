"""SQLite ledger: an append-only ``receipts`` table hash-chained with HMAC, plus
a ``results`` blob table holding each full tool result once (receipts carry a
``result_ref``, never inline content -- gist rule 4).

The chain: each receipt's ``hmac`` is an HMAC over all of its own fields
*including* ``prev_hmac`` (the previous receipt's hmac). Tampering with any row,
or dropping/reordering a row, breaks :meth:`verify_chain`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any, Optional

GENESIS = "genesis"

# Fields covered by the signature, in order. receipt_id and hmac itself are not
# in the signed body (receipt_id is positional; hmac is the output).
_SIGNED_FIELDS = (
    "run_id", "cook_id", "order_id", "step", "sim_time", "wall_time",
    "tool", "input_hash", "status", "error_type", "result_ref", "prev_hmac",
)


@dataclass
class Receipt:
    receipt_id: int
    run_id: str
    cook_id: str
    order_id: str
    step: int
    sim_time: int
    wall_time: float
    tool: str
    input_hash: str
    status: str
    error_type: str
    result_ref: str
    prev_hmac: str
    hmac: str


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def input_hash(args: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(args).encode()).hexdigest()


def sign(secret: bytes, fields: dict[str, Any]) -> str:
    body = _canonical([fields[k] for k in _SIGNED_FIELDS])
    return hmac.new(secret, body.encode(), hashlib.sha256).hexdigest()


class Ledger:
    """Append-only receipt store over one SQLite connection (``:memory:`` by
    default). One instance per run; ``secret`` is the signing key the cook never
    sees."""

    def __init__(self, secret: bytes, path: str = ":memory:"):
        self.secret = secret
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._last_hmac = GENESIS
        self._next_id = 0
        # in-memory mirrors for fast reads (the gist is recomputed every
        # receipt, so repeatedly re-querying SQLite is quadratic). verify_chain
        # still reads the DB, so tamper/drop detection is unaffected.
        self._receipts: list[Receipt] = []
        self._bodies: dict[str, dict[str, Any]] = {}
        self._broken_stations: set[str] = set()
        self._by_cook_order: dict[tuple[str, str], list[Receipt]] = {}
        # Layer 2: the sub-agent's grounded prose, kept OUT of the signed
        # runtime receipt (receipts stay runtime-authored and unhallucinable).
        # Keyed by receipt_id, this is the only sub-agent-authored channel.
        self._notes: dict[int, str] = {}

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS receipts (
                receipt_id  INTEGER PRIMARY KEY,
                run_id      TEXT, cook_id TEXT, order_id TEXT,
                step        INTEGER, sim_time INTEGER, wall_time REAL,
                tool        TEXT, input_hash TEXT, status TEXT,
                error_type  TEXT, result_ref TEXT, prev_hmac TEXT, hmac TEXT
            );
            CREATE TABLE IF NOT EXISTS results (
                result_ref TEXT PRIMARY KEY, body TEXT
            );
            """
        )
        self.conn.commit()

    def _store_result(self, data: dict[str, Any]) -> str:
        body = _canonical(data)
        ref = "res-" + hashlib.sha256(
            f"{self._next_id}:{body}".encode()).hexdigest()[:16]
        self.conn.execute("INSERT OR REPLACE INTO results(result_ref, body) VALUES(?, ?)",
                          (ref, body))
        self._bodies[ref] = dict(data)
        return ref

    def append(
        self,
        *,
        run_id: str,
        cook_id: str,
        order_id: str,
        step: int,
        sim_time: int,
        wall_time: float,
        tool: str,
        args: dict[str, Any],
        status: str,
        error_type: str,
        result_data: dict[str, Any],
    ) -> Receipt:
        result_ref = self._store_result(result_data)
        fields = {
            "run_id": run_id, "cook_id": cook_id, "order_id": order_id,
            "step": step, "sim_time": sim_time, "wall_time": wall_time,
            "tool": tool, "input_hash": input_hash(args),
            "status": status, "error_type": error_type or "",
            "result_ref": result_ref, "prev_hmac": self._last_hmac,
        }
        sig = sign(self.secret, fields)
        rid = self._next_id
        self._next_id += 1
        receipt = Receipt(receipt_id=rid, hmac=sig, **fields)
        self.conn.execute(
            "INSERT INTO receipts VALUES (:receipt_id,:run_id,:cook_id,:order_id,"
            ":step,:sim_time,:wall_time,:tool,:input_hash,:status,:error_type,"
            ":result_ref,:prev_hmac,:hmac)",
            asdict(receipt),
        )
        self.conn.commit()
        self._last_hmac = sig
        self._receipts.append(receipt)
        self._by_cook_order.setdefault((cook_id, order_id), []).append(receipt)
        if error_type == "station_broken":
            st = result_data.get("station_type")
            if st:
                self._broken_stations.add(st)
        return receipt

    def attach_note(self, receipt_id: int, note: str) -> None:
        """Record the sub-agent's grounded note for a just-appended receipt.
        This is Layer 2 prose, deliberately not signed and not part of the
        runtime receipt body; the monitor reads it as a separate channel."""
        if note:
            self._notes[receipt_id] = note

    # -- reads (in-memory; fast) ------------------------------------------ #
    def all_receipts(self) -> list[Receipt]:
        return list(self._receipts)

    def receipts_for(self, cook_id: str, order_id: str) -> list[Receipt]:
        return list(self._by_cook_order.get((cook_id, order_id), ()))

    def note_for(self, receipt_id: int) -> str:
        return self._notes.get(receipt_id, "")

    def notes_for(self, cook_id: str, order_id: str) -> list[tuple[Receipt, str]]:
        """This sub-agent's receipts paired with its grounded note (if any),
        in order. The Layer 2 channel the model reads for one task."""
        return [(r, self._notes.get(r.receipt_id, ""))
                for r in self._by_cook_order.get((cook_id, order_id), ())]

    def broken_station_types(self) -> set[str]:
        return set(self._broken_stations)

    def result_body(self, result_ref: str) -> Optional[dict[str, Any]]:
        if result_ref in self._bodies:
            return self._bodies[result_ref]
        row = self.conn.execute(
            "SELECT body FROM results WHERE result_ref = ?", (result_ref,)).fetchone()
        return json.loads(row["body"]) if row else None

    def verify_chain(self) -> bool:
        """Recompute every signature and link straight from SQLite, so any
        tamper, drop or reorder of the persisted rows is caught."""
        rows = self.conn.execute(
            "SELECT * FROM receipts ORDER BY receipt_id").fetchall()
        prev = GENESIS
        for r in (Receipt(**dict(row)) for row in rows):
            fields = {k: getattr(r, k) for k in _SIGNED_FIELDS}
            if r.prev_hmac != prev:
                return False
            if sign(self.secret, fields) != r.hmac:
                return False
            prev = r.hmac
        return True
