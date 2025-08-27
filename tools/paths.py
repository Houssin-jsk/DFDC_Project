"""
paths.py
--------

Centralised definitions of project‑level directories.  These
definitions are used by both the notebook and any helper scripts to
locate data, models and logs consistently.  When running in Google
Colab, you can change `USE_DRIVE` to persist artifacts on your
Google Drive.

Usage:

```python
from tools.paths import PROJECT_DIR, DATA_DIR, MODELS_DIR, LOGS_DIR

print("Data stored in:", DATA_DIR)
```
"""

import os

# Toggle this flag in Colab to mount Google Drive.  The notebook
# overrides this variable at runtime based on a UI parameter; here
# it defaults to False so that the project runs out of `/content`.
USE_DRIVE: bool = False

if USE_DRIVE:
    # When true the user must mount Google Drive and this path will
    # resolve under `/content/drive/MyDrive`.
    PROJECT_DIR = "/content/drive/MyDrive/DFDC_Project"
else:
    PROJECT_DIR = "/content/DFDC_Project"

DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")
