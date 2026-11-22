"""Optional FastAPI skin over the same Chapter 43 handlers.

This module imports FastAPI only when you run it. The book service itself is
stdlib HTTP so a machine without FastAPI can still serve and be tested.
"""
from __future__ import annotations

# The body is a sketch for readers. The canary does not import this file.


def build_app(backend, dest: str):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    from fieldnote.serve.handlers import ExtractRequest, handle_extract

    app = FastAPI(title="Fieldnote extract", version="0")

    class Body(BaseModel):
        text: str
        request_id: str = ""
        stream: bool = False

    @app.get("/health")
    def health():
        return {"status": "ok", "dest": dest}

    @app.get("/ready")
    def ready():
        if not backend.ready():
            raise HTTPException(status_code=503, detail="not ready")
        return {"ready": True, "dest": dest}

    @app.post("/v1/extract")
    def extract(body: Body):
        res = handle_extract(ExtractRequest(body.text, body.request_id, body.stream), backend, dest)
        payload = {"ok": res.ok, "filed": res.filed, "record": res.record, "raw": res.raw,
                   "error": res.error, "dest": res.dest, "request_id": res.request_id,
                   "stamps_ms": res.stamps_ms}
        if not res.ok:
            raise HTTPException(status_code=res.status, detail=payload)
        return payload

    return app
