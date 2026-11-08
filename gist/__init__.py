"""The monotone projection (the gist) and the predicates over it.

The gist is computed by code from the receipt ledger, per cook+order. Every
field is a join-semilattice value: it only grows, rises toward a bound, shrinks
toward a bound, or moves forward on a DAG. It is the only thing the scheduler
and the decision model see.
"""
