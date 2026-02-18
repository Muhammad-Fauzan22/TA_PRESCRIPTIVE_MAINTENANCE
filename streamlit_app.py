import os
import sys

# Streamlit Cloud needs to know where the modules are
# Add the current directory to sys.path so we can import from dashboard/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the main app function or run the script
# Since dashboard/app.py runs as a script, we can execute it via runpy or just import it
# However, Streamlit assumes the file it runs IS the script. 
# The best way for a "proxy" file is often just to point Streamlit Cloud to dashboard/app.py
# BUT, if we want this file to work as a redirect:

from dashboard import app

# Note: This might not work perfectly because app.py has script-level code (st.set_page_config etc)
# that executes on import. 
# A safer bet for Streamlit Cloud is strictly pointing it to 'dashboard/app.py' in the settings.
# But since the user wants it to "just work" and might be stuck on the default:

if __name__ == "__main__":
    pass
