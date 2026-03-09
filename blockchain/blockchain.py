import hashlib
import json
import time
import os

BLOCKCHAIN_FILE = "blockchain/blockchain.json"


def load_chain():
    if not os.path.exists(BLOCKCHAIN_FILE):
        return []

    with open(BLOCKCHAIN_FILE, "r") as f:
        return json.load(f)


def save_chain(chain):
    with open(BLOCKCHAIN_FILE, "w") as f:
        json.dump(chain, f, indent=4)


def calculate_hash(block):

    block_string = json.dumps(block, sort_keys=True).encode()

    return hashlib.sha256(block_string).hexdigest()


def create_block(data):

    chain = load_chain()

    previous_hash = "0"

    if len(chain) > 0:
        previous_hash = chain[-1]["hash"]

    block = {
        "index": len(chain) + 1,
        "timestamp": time.time(),
        "data": data,
        "previous_hash": previous_hash
    }

    block["hash"] = calculate_hash(block)

    chain.append(block)

    save_chain(chain)

    return block

def verify_chain():

    chain = load_chain()

    for i in range(len(chain)):

        block = chain[i]

        # Recalculate hash
        recalculated_hash = calculate_hash({
            "index": block["index"],
            "timestamp": block["timestamp"],
            "data": block["data"],
            "previous_hash": block["previous_hash"]
        })

        if block["hash"] != recalculated_hash:
            return False

        # Check chain linkage
        if i > 0:
            if block["previous_hash"] != chain[i-1]["hash"]:
                return False

    return True