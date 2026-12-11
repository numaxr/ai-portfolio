"""No RPC URLs or private keys: every instance starts an in-memory chain."""
import json
from pathlib import Path
from threading import RLock

from eth_tester import EthereumTester, PyEVMBackend
from web3 import EthereumTesterProvider, Web3

ARTIFACT = Path(__file__).resolve().parents[1] / "build" / "Crowdfunding.json"


class LocalChain:
    def __init__(self):
        if not ARTIFACT.is_file():
            raise RuntimeError("Compile the contract first with npm ci && npm run build.")
        compiled = json.loads(ARTIFACT.read_text())
        self.tester = EthereumTester(backend=PyEVMBackend())
        self.web3 = Web3(EthereumTesterProvider(self.tester))
        self.accounts = self.web3.eth.accounts
        self.lock = RLock()
        factory = self.web3.eth.contract(abi=compiled["abi"], bytecode=compiled["bytecode"])
        receipt = self.web3.eth.wait_for_transaction_receipt(factory.constructor().transact({
            "from": self.accounts[0]
        }))
        self.contract = self.web3.eth.contract(address=receipt.contractAddress, abi=compiled["abi"])

    @property
    def now(self) -> int:
        return self.web3.eth.get_block("latest").timestamp

    def execute(self, method, slot: int, value: int = 0):
        tx = method.transact({"from": self.accounts[slot], "value": value})
        return self.web3.eth.wait_for_transaction_receipt(tx)

    def exists(self, campaign_id: int) -> bool:
        return 0 <= campaign_id < self.contract.functions.count().call()

    def campaign(self, campaign_id: int) -> dict:
        creator, goal, deadline, raised, claimed = self.contract.functions.campaigns(campaign_id).call()
        status = ("claimed" if claimed else "open" if self.now < deadline else
                  "successful" if raised >= goal else "refundable")
        return {
            "id": campaign_id, "creator": creator, "goal_wei": str(goal),
            "deadline_unix": deadline, "raised_wei": str(raised),
            "status": status, "network": "in-memory-test-only",
        }

    def advance(self, seconds: int) -> int:
        self.tester.time_travel(self.now + seconds)
        self.tester.mine_block()
        return self.now
