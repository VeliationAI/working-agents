"""Submission agent for local runs: scripted solvers for the sample games, solvers.generic otherwise."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solvers.dispatch import Agent  # noqa: E402,F401
