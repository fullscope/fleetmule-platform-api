"""Molly Query: a governed, read-only query over a carrier's records.

Molly sends a structured JSON query (:mod:`.schemas`); the engine compiles it to
SQLAlchemy Core from the catalog only (:mod:`.catalog`), with the tenant filter,
permission and column-exposure rules applied server-side. The model never writes
SQL, and the company always comes from the authenticated route, never the body.

Contract: ``docs/tickets/molly-query/MQ-00-CONTRACT.md`` (workspace root).
"""
