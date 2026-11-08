"""Deterministic, LLM-free discrete-event job-shop simulator.

The engine knows nothing about kitchens or models. A skin (see ``kitchen/``)
configures station types, step types and recipes; the engine turns a seed into
a reproducible stream of arrivals, stock, events and typed tool results.
"""
