import importlib.util
import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).parent / "app.py"

# start the web app. extra arguments are passed to streamlit, e.g. tiktoksearch-web --server.port 8600
def main():
    if importlib.util.find_spec("streamlit") is None:
        sys.exit('The web app is not installed: pip install -e ".[web]"')
    command = [
        sys.executable, "-m", "streamlit", "run", str(APP_PATH),
        # only this computer can open the app. without this, everyone on the same network can
        "--server.address", "localhost",
        # don't ask for an email address the first time streamlit runs
        "--server.showEmailPrompt", "false",
        "--browser.gatherUsageStats", "false",
        # reloading on code changes is only useful for development, and it scans all of torch
        "--server.fileWatcherType", "none",
        # hide the "Deploy" button, the app is only meant to run on this computer
        "--client.toolbarMode", "minimal",
        *sys.argv[1:],
    ]
    try:
        sys.exit(subprocess.run(command).returncode)
    except KeyboardInterrupt:
        # the user pressed ctrl+c, streamlit has already stopped
        pass


if __name__ == "__main__":
    main()
