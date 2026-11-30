"""Experiment 05: DAPO correctness checks (docs/evidence/verification-design.md).

oracle.py  reference implementation written only from the DAPO paper
config.py  the DAPO settings we run (single source for the launcher check and the tests)
sut.py     "system under test": thin adapters onto the verl code that actually runs, with
           optional injected bugs (DAPO_MUTANT) for the mutation tests
"""
