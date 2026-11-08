"""The external monitor.

Runs once per receipt, between the receipt and the cook's next call, and costs
the cook zero tokens. The gate recomputes the gist, evaluates the monotone
predicates in code, and only calls a decision model for the classifications code
cannot make. Its contribution -- and its only price -- is a controlled rate of
false interventions.
"""
