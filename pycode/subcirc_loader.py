from loguru import logger
from pathlib import Path
import json


def get_subcircuit_by_node(circuit_name: str, node_id: int = -1, SUBCIRC_DIR: str = "../subcircuits"):
    dir = Path(SUBCIRC_DIR + "/" + circuit_name)
    out = dict()
    if node_id == -1:
        for file in dir.glob("*.json"):
            with file.open("r", encoding="utf-8") as f:
                data = json.load(f)

            x = data["root"]["var"]
            y = [d["var"] for d in data["inputs"]] + [d["var"] for d in data["nodes"]]
            out[x] = y
    else:
        pass # logic for if you want subcircuits only to a certain circuit. Todo: soon?

    return out



if __name__ == "__main__":
    logger.info("Subcircuit dataset testing")

    dset = get_subcircuit_by_node(circuit_name="abc4")
    for key, val in dset.items():
        logger.info(f"{key}: {val}")
    # logger.info(dset)
