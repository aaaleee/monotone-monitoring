"""Experiment stages. Each writes per-order rows (CSV) plus a JSON of config,
seeds and model strings, so analysis re-reads them without re-running.

Stage 1 is ``validate`` -- the no-API pipeline check that gates everything after
it. Later stages (model-gate, calibrate, the rho sweep, abort-path, ladder) are
built once a real cook client is attached.
"""
