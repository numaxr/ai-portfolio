"""Run locally with python -m uvicorn crowdfund.api:app --host 127.0.0.1."""
from contextlib import asynccontextmanager

from eth_tester.exceptions import TransactionFailed
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from web3.exceptions import ContractLogicError

from crowdfund.chain import LocalChain
from crowdfund.risk import demo_score, model_and_report

WEI = 10**18
MAX_WEI = 100 * WEI


class Account(BaseModel):
    account_slot: int = Field(ge=0, le=9)


class Create(Account):
    goal_wei: int = Field(ge=10**16, le=MAX_WEI)
    duration_seconds: int = Field(ge=60, le=30 * 24 * 3600)


class Fund(Account):
    value_wei: int = Field(gt=0, le=MAX_WEI)


class Advance(BaseModel):
    seconds: int = Field(ge=2, le=31 * 24 * 3600)


class CampaignSignals(BaseModel):
    description_words: int = Field(ge=0, le=1000)
    update_count: int = Field(ge=0, le=30)


@asynccontextmanager
async def lifespan(app):
    app.state.chain = LocalChain()
    yield


app = FastAPI(title="Local Crowdfunding Lab", version="1.0", lifespan=lifespan)


def get_chain(request: Request) -> LocalChain:
    return request.app.state.chain


def require_campaign(chain, campaign_id):
    if not chain.exists(campaign_id):
        raise HTTPException(404, "Campaign not found.")


def transact(chain, method, slot, value=0):
    try:
        return chain.execute(method, slot, value)
    except (TransactionFailed, ContractLogicError):
        raise HTTPException(409, "Contract rejected this action in the current campaign state.") from None


@app.get("/health")
def health(request: Request):
    chain = get_chain(request)
    with chain.lock:
        return {"network": "in-memory-test-only", "contract": chain.contract.address, "time": chain.now}


@app.post("/campaigns", status_code=201)
def create(request: Request, body: Create):
    c = get_chain(request)
    with c.lock:
        receipt = transact(c, c.contract.functions.create(body.goal_wei, body.duration_seconds), body.account_slot)
        event = c.contract.events.Created().process_receipt(receipt)[0]
        return c.campaign(event.args.id)


@app.get("/campaigns/{campaign_id}")
def get_campaign(request: Request, campaign_id: int):
    c = get_chain(request)
    with c.lock:
        require_campaign(c, campaign_id)
        return c.campaign(campaign_id)


@app.post("/campaigns/{campaign_id}/fund")
def fund(request: Request, campaign_id: int, body: Fund):
    c = get_chain(request)
    with c.lock:
        require_campaign(c, campaign_id)
        transact(c, c.contract.functions.fund(campaign_id), body.account_slot, body.value_wei)
        return c.campaign(campaign_id)


@app.post("/campaigns/{campaign_id}/claim")
def claim(request: Request, campaign_id: int, body: Account):
    c = get_chain(request)
    with c.lock:
        require_campaign(c, campaign_id)
        transact(c, c.contract.functions.claim(campaign_id), body.account_slot)
        return c.campaign(campaign_id)


@app.post("/campaigns/{campaign_id}/refund")
def refund(request: Request, campaign_id: int, body: Account):
    c = get_chain(request)
    with c.lock:
        require_campaign(c, campaign_id)
        receipt = transact(c, c.contract.functions.refund(campaign_id), body.account_slot)
        event = c.contract.events.Refunded().process_receipt(receipt)[0]
        return {**c.campaign(campaign_id), "refunded_wei": str(event.args.amount)}


@app.post("/demo/time")
def time_travel(request: Request, body: Advance):
    c = get_chain(request)
    with c.lock:
        return {"time": c.advance(body.seconds), "network": "in-memory-test-only"}


@app.post("/campaigns/{campaign_id}/risk")
def risk(request: Request, campaign_id: int, signals: CampaignSignals):
    c = get_chain(request)
    with c.lock:
        require_campaign(c, campaign_id)
        _, goal, deadline, _, _ = c.contract.functions.campaigns(campaign_id).call()
        # API creation always records the fixed duration in a local transaction log.
        event = c.contract.events.Created().get_logs(
            from_block=0, to_block="latest", argument_filters={"id": campaign_id}
        )[0]
        start = c.web3.eth.get_block(event.blockNumber).timestamp
    return {
        "synthetic_label_score": demo_score([
            goal / WEI, (deadline - start) / 3600, signals.description_words, signals.update_count
        ]),
        "notice": "Synthetic demonstration only. Not a real fraud score or funding decision.",
    }


@app.get("/demo/model")
def model():
    return model_and_report()[1]
