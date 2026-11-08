"""Runtime-signed, append-only tool receipts.

A receipt is written by the wrapper from the *actual* call and the *actual*
result, never by the model, so it cannot be hallucinated. The ledger is
append-only and hash-chained; each receipt is HMAC-signed with a runtime secret
the cook never sees.
"""
