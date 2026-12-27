import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.tool_demo import demo


if __name__ == "__main__":
    print(json.dumps(demo()))
