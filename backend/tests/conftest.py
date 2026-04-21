"""Pytest bootstrap: add backend/ to sys.path so `import src.*` works."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # backend/
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
