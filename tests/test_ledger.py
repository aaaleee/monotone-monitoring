"""Ledger integrity: the hash chain validates after a run, and any tamper,
drop or reorder breaks verification."""

from jobshop.events import advance
from jobshop.state import JobStatus
from kitchen.build import build_kitchen
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper
from cook.scripted import ScriptedCook, accept


def _run_one_order(seed=1):
    k = build_kitchen(run_seed=seed, n_cooks=1, n_orders=1, horizon=480)
    s = k.state
    advance(s)  # first arrival
    order = next(j for j in s.jobs.values())
    ledger = Ledger(secret=b"test-secret")
    wrapper = ToolWrapper(s, ledger, run_id=f"run-{seed}")
    accept(s, "cook-0", order.job_id)
    ScriptedCook().run_order(wrapper, s, "cook-0", order.job_id)
    return ledger


def test_chain_validates_after_run():
    ledger = _run_one_order()
    assert len(ledger.all_receipts()) > 0
    assert ledger.verify_chain()


def test_tampered_row_fails():
    ledger = _run_one_order()
    # rewrite a field on the first receipt -- any edit must break the chain
    ledger.conn.execute("UPDATE receipts SET tool='HACKED' WHERE receipt_id=0")
    ledger.conn.commit()
    assert not ledger.verify_chain()


def test_dropped_row_fails():
    ledger = _run_one_order()
    rid = ledger.all_receipts()[1].receipt_id
    ledger.conn.execute("DELETE FROM receipts WHERE receipt_id=?", (rid,))
    ledger.conn.commit()
    assert not ledger.verify_chain()


def test_receipts_reference_results_never_inline():
    ledger = _run_one_order()
    for r in ledger.all_receipts():
        assert r.result_ref.startswith("res-")
        assert ledger.result_body(r.result_ref) is not None
