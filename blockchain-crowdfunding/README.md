# Blockchain Crowdfunding Lab

An independent portfolio recreation of a final-year project: an Ethereum smart contract for all-or-nothing crowdfunding, a FastAPI layer, and a small neural network that illustrates off-chain campaign scoring.

**Local simulation only.** Every server process deploys a fresh contract on an in-memory PyEVM chain. Funds are preloaded test balances with no monetary value. There is no mainnet connection, wallet setup, private key configuration, or data persistence. Do not deploy this demo contract or expose the development API publicly.

## Run locally

Tested with Python 3.12 and Node 24 (CI targets Node 22).

```bash
npm ci
npm run build
python -m venv .venv
source .venv/bin/activate  # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn crowdfund.api:app --host 127.0.0.1 --port 8000
```

Open [the interactive API docs](http://127.0.0.1:8000/docs). The API's `account_slot` chooses an unlocked simulated account (0 through 9). Supply wei amounts as decimal strings to avoid client-side rounding.

## Try a complete funding lifecycle

Run in a second terminal after starting a fresh instance. These calls use the first campaign (ID 0).

```bash
base=http://127.0.0.1:8000
curl -sS -X POST "$base/campaigns" -H 'Content-Type: application/json' \
  -d '{"account_slot":0,"goal_wei":"1000000000000000000","duration_seconds":60}'
curl -sS -X POST "$base/campaigns/0/fund" -H 'Content-Type: application/json' \
  -d '{"account_slot":1,"value_wei":"1000000000000000000"}'
curl -sS -X POST "$base/demo/time" -H 'Content-Type: application/json' -d '{"seconds":61}'
curl -sS -X POST "$base/campaigns/0/claim" -H 'Content-Type: application/json' \
  -d '{"account_slot":0}'
```

For a failed campaign, fund it below its goal, advance simulation time past the deadline and call `POST /campaigns/{id}/refund` as the contributor. `raised_wei` is the gross amount raised before any refunds, not the current escrow balance.

## How it works

- **Solidity:** The contract holds pledges until the deadline. The creator can claim a successful campaign; if it misses the goal, contributors can each withdraw their own funds.
- **REST:** FastAPI deploys the compiled contract into a disposable PyEVM backend and validates requests before invoking it. The time-control route exists only to let the learner complete a lifecycle quickly.
- **Risk model:** `POST /campaigns/{id}/risk` accepts `description_words` (0–1,000) and `update_count` (0–30). It combines these with the campaign’s goal and duration. A two-hidden-layer MLP learns from 2,000 seeded, synthetic examples scored by an intentionally invented labeling rule. Scaling is fitted on training data only; `GET /demo/model` reports performance on a stratified holdout.

The risk score is not a real fraud estimate, determines nothing on-chain, and must not be used to screen real campaigns. The contract is not audited or production escrow. There is no real custody, public deployment or authentication.

Background: [Solidity contract patterns](https://docs.soliditylang.org/en/latest/common-patterns.html), [Web3.py providers](https://web3py.readthedocs.io/en/stable/providers.html), [scikit-learn MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).

## Tests

```bash
npm run build
python -m unittest discover -s tests -v
```

The tests exercise the real FastAPI entry point, deploy Solidity bytecode into the simulated EVM and check both settlement paths, test-only startup, request validation, and the synthetic scoring response.
