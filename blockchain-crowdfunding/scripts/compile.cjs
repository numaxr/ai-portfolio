const fs = require("node:fs");
const path = require("node:path");
const solc = require("solc");
const root = path.join(__dirname, "..");
const source = fs.readFileSync(path.join(root, "contracts/Crowdfunding.sol"), "utf8");
const input = {
  language: "Solidity",
  sources: { "Crowdfunding.sol": { content: source } },
  settings: {
    optimizer: { enabled: true, runs: 200 },
    evmVersion: "shanghai",
    outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } }
  }
};
const result = JSON.parse(solc.compile(JSON.stringify(input)));
for (const item of result.errors ?? []) console.error(item.formattedMessage);
if (result.errors?.some(item => item.severity === "error")) process.exit(1);
const compiled = result.contracts["Crowdfunding.sol"].Crowdfunding;
const out = path.join(root, "build");
fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(path.join(out, "Crowdfunding.json"), JSON.stringify({
  abi: compiled.abi, bytecode: "0x" + compiled.evm.bytecode.object
}));
console.log("Compiled Crowdfunding using " + solc.version());
