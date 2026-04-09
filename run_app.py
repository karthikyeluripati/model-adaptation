"""
Start the Model Adaptation Dashboard.

Usage:
    python run_app.py
    python run_app.py --port 8080
    python run_app.py --host 0.0.0.0 --port 8000

Then open: http://localhost:8000
"""
import argparse
import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="Start the Model Adaptation Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Enable hot-reload (dev mode)")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("uvicorn not installed. Run: pip install uvicorn fastapi jinja2")
        sys.exit(1)

    print(f"\n Model Adaptation Dashboard")
    print(f" http://{args.host}:{args.port}\n")
    uvicorn.run(
        "app.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
