"""
Main entry point for the FastAPI server.
Run: python main.py
Or:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.app import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
