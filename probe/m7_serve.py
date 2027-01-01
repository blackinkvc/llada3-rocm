"""M7: launch the OpenAI-compatible HTTP server for the streaming LLaDA3 runtime.

Usage:
  python probe/m7_serve.py --port 8080 --engine ar --thinking off
  python probe/m7_serve.py --port 8080 --engine selfspec --width 8   # greedy only

Then any OpenAI client can use base_url http://127.0.0.1:8080/v1 (model "llada3-air").
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from llada3_rocm.server import main  # noqa: E402

if __name__ == "__main__":
    main()
