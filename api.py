"""
Read-only REST API over the same service layer as the agent. Run with:
    uvicorn api:app --reload
Interactive docs are at /docs.

There is no authentication: keep it on a local or private network.
"""
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse

from agent import db, service

app = FastAPI(title="TeleConnect retention API", version="1.0")


@app.exception_handler(service.UnknownCustomer)
def unknown_customer(_, error):
    return JSONResponse(status_code=404, content={"detail": str(error)})


@app.get("/health")
def health():
    return {"status": "ok", "customers": len(service.CUSTOMERS)}


@app.get("/customers/{customer_id}")
def customer(customer_id: str):
    return service.get_profile(customer_id)


@app.get("/customers/{customer_id}/risk")
def risk(customer_id: str):
    return service.assess_risk(customer_id)


@app.get("/customers/{customer_id}/offers")
def offers(customer_id: str):
    return service.offers_for(customer_id)


@app.get("/interactions")
def interactions(limit: int = Query(100, ge=1, le=1000)):
    """Recorded call outcomes, newest first."""
    return db.fetch("interactions", limit)


@app.get("/escalations")
def escalations(limit: int = Query(100, ge=1, le=1000)):
    """Cases handed to a person, newest first."""
    return db.fetch("escalations", limit)
