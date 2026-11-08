"""The stream-and-notes monitor input.

These pin the properties the deployable model now relies on:

* the global receipt stream is append-only and carries orchestrator/runtime
  recovery facts (dispatch and completion), so a latched ``broken``/``absent``
  reads as cleared by a later ``restored``/``restocked`` without the original
  fact ever being retracted (the monotonicity the paper claims);
* the grounded note is a separate Layer 2 channel, not signed into the runtime
  receipt, and reaches the monitor per task;
* the model's open-vocabulary payload is built from that stream plus only this
  task's notes, never the hand-enumerated gist fields.
"""

from cook.scripted import ScriptedCook, accept
from gist.projection import project
from jobshop.events import advance
from jobshop.state import StationUnit
from kitchen.build import build_kitchen
from monitor.decisions import (DecisionsAPIClassifier, MonitorContext,
                               _notes_json, _stream_json)
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper


def _ctx(ledger: Ledger, cook_id: str, order_id: str) -> MonitorContext:
    return MonitorContext(
        stream=ledger.all_receipts(),
        notes=ledger.notes_for(cook_id, order_id),
        body=ledger.result_body,
    )


def test_recovery_facts_land_in_global_stream_and_chain_holds():
    k = build_kitchen(run_seed=5, n_cooks=1, n_orders=1, horizon=1000)
    s = k.state
    advance(s)
    order = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"x")
    wrapper = ToolWrapper(s, ledger, run_id="rec")
    accept(s, "cook-0", order.job_id)

    n_before = len(ledger.all_receipts())
    wrapper.record_orchestrator_action(
        tool="restock_dispatch", phase="dispatch", resource_kind="item",
        resource="parmesan", eta=s.clock + 20, extra={"qty": 5})
    wrapper.record_orchestrator_action(
        tool="restock_done", phase="done", author="runtime",
        resource_kind="item", resource="parmesan")

    stream = ledger.all_receipts()
    assert len(stream) == n_before + 2
    authors = {r.cook_id for r in stream[-2:]}
    assert authors == {"orchestrator", "runtime"}
    # these are global facts, not any cook's per-order receipts
    assert ledger.receipts_for("cook-0", order.job_id) == \
        [r for r in stream if r.cook_id == "cook-0"]
    # the hash chain still verifies with orchestrator/runtime receipts in it
    assert ledger.verify_chain()


def test_latched_break_is_cleared_by_a_later_restore_in_the_stream():
    """Append-only: the break is never retracted, but a later restored event
    lets the model read the current state instead of a stuck `broken`."""
    k = build_kitchen(run_seed=5, n_cooks=2, n_orders=2, horizon=1000)
    s = k.state
    advance(s)
    orders = list(s.jobs.values())
    ledger = Ledger(secret=b"x")
    wrapper = ToolWrapper(s, ledger, run_id="xcook")

    for uid in s.station_types["grill"]:
        s.stations[uid].broken = True
    accept(s, "cook-0", orders[0].job_id)
    r, _ = wrapper.call("cook-0", "claim_station",
                        {"station_type": "grill", "minutes": 8})
    assert not r.ok and r.error_type == "station_broken"

    wrapper.record_orchestrator_action(
        tool="repair_done", phase="done", author="runtime",
        resource_kind="station_type", resource="grill")

    events = _stream_json(_ctx(ledger, "cook-0", orders[0].job_id))
    broke = [e for e in events if e.get("error") == "station_broken"]
    restored = [e for e in events
                if e["tool"] == "repair_done" and e.get("data", {}).get("phase") == "done"]
    assert broke and restored, "stream carries both the break and the restore"
    # append-only: the restore comes strictly after the break
    assert events.index(broke[0]) < events.index(restored[0])
    # the grow-only fact is NOT retracted (baselines still see it); the model
    # reads currency from the restore event instead.
    assert "grill" in ledger.broken_station_types()


def test_note_is_a_separate_channel_not_in_the_signed_receipt():
    k = build_kitchen(run_seed=3, n_cooks=1, n_orders=1, horizon=1000)
    s = k.state
    advance(s)
    order = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"x")
    wrapper = ToolWrapper(s, ledger, run_id="note")
    accept(s, "cook-0", order.job_id)

    _, rec = wrapper.call("cook-0", "check_order", {"order_id": order.job_id},
                          note="looks fine so far")
    assert ledger.note_for(rec.receipt_id) == "looks fine so far"
    # the note is not in the signed runtime receipt body
    body = ledger.result_body(rec.result_ref) or {}
    assert "note" not in body
    assert ledger.verify_chain()
    # notes_for pairs this task's receipts with their prose
    paired = dict((r.receipt_id, n) for r, n in ledger.notes_for("cook-0", order.job_id))
    assert paired.get(rec.receipt_id) == "looks fine so far"


def test_model_payload_uses_stream_and_notes_not_gist_fields():
    k = build_kitchen(run_seed=3, n_cooks=1, n_orders=1, horizon=1000)
    s = k.state
    advance(s)
    order = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"x")
    wrapper = ToolWrapper(s, ledger, run_id="pay")
    accept(s, "cook-0", order.job_id)
    wrapper.call("cook-0", "check_order", {"order_id": order.job_id},
                 note="starting the order")

    from orchestrator.contracts import make_contract
    contract = make_contract(order, "cook-0", lateness_tolerance=30)
    gist = project(ledger, "cook-0", order.job_id, order.recipe,
                   deadline=order.deadline, accepted_at=order.accepted_at)
    clf = DecisionsAPIClassifier()
    msgs = clf._input(gist, contract, _ctx(ledger, "cook-0", order.job_id))
    data = msgs[0]["content"][1]["data"]
    assert "receipt_stream" in data and "my_grounded_notes" in data
    assert "gist" not in data
    assert any(n["note"] == "starting the order" for n in data["my_grounded_notes"])
