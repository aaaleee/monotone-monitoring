"""Cooks. The scripted cook is a deterministic, LLM-free executor used to
validate the whole pipeline before any API model is attached; the real OpenAI
client lands in a later increment behind the same tool-call interface.
"""
