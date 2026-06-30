"""
IntelliModel core package.

This package is the clean re-architecture of the IntelliModel backend:
a single in-process LangGraph pipeline over a typed state object, structured
LLM outputs, a unified self-healing code executor, and MCP + REST front-doors.

During the migration it lives alongside the legacy agents
(``Pre Processing Agent/``, ``LLM Orchestrator/``, ``Improvement Agent/`` and
``master_orchestrator.py``). Those keep working until the graph (Phase 3) and
the API switch (Phase 4) replace them.
"""

__all__ = ["config", "schemas"]
