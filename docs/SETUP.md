# Local Setup

1. Install Python 3.11 or newer.
2. Create an environment: `py -3.11 -m venv .venv`
3. Activate in PowerShell: `.\.venv\Scripts\Activate.ps1`
4. Upgrade packaging tools: `python -m pip install --upgrade pip`
5. Install only the current phase extras, for example:
   - data exploration: `pip install -e ".[data,dev]"`
   - recommendation training later: `pip install -e ".[data,ml,dev]"`
   - serving later: `pip install -e ".[serving]"`
6. Copy `.env.example` to `.env` if local settings are needed.

Do not install the full ML stack until the data pipeline and sample strategy are validated.
