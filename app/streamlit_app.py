import sys
from pathlib import Path

# Entry point: `streamlit run app/streamlit_app.py` (from any directory).
# Streamlit puts app/ on sys.path, not the repo root, so add the root for the
# `app.` and `src.` imports (the process pool's workers inherit sys.path).
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Streamlit runs this file as __main__, and on Windows every worker of the
# process pool imports the main module again (spawn). Behind this guard a
# worker imports nothing more: no Streamlit and no second copy of the app.
if __name__ == "__main__":
    from app.dashboard_page import main

    main()
