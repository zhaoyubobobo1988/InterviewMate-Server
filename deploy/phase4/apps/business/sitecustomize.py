"""Install the Phase 4 Celery publish hook inside Beat without task changes."""
try:
    from phase4_celery import install as _install
    _install("beat", "interviewmate.business")
except Exception:
    # Observability must never prevent Beat from starting.
    pass
