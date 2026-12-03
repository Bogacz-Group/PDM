# Selecting Python and creating an environment

Each figure directory specifies its own tested Python version and dependency
file. Create a separate environment inside that directory. The spelling of the
Python command is installation-dependent; its version is what matters.

## Linux and macOS

For a directory specifying Python 3.11, first check the intended executable:

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip --version
python -m pip install -r requirements.txt
python -m pip check
```

If `python3.11` is unavailable, check `python --version` or `python3 --version`.
If one reports the required version, use that executable to create the
environment, for example `python -m venv .venv`. Do not assume that every command
named `python` selects Python 3.11. For directories documenting another Python
version, select that version instead.

Activation is optional. The equivalent commands for an environment already
created in the current directory are:

```bash
.venv/bin/python --version
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

Always use the environment's interpreter to run the reproduction script too.

## Windows

Where the Python launcher is installed and Python 3.11 is available:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

These commands do not require changing PowerShell's activation policy. If using
activation, PowerShell uses `.\.venv\Scripts\Activate.ps1`, while Command Prompt
uses `.venv\Scripts\activate.bat`. If the launcher is unavailable, a verified
`python` executable of the required version can create the environment instead.

## What installation checks establish

`python --version` checks the interpreter; `python -m pip --version` identifies
the associated installer. `pip check` tests dependency consistency. A script's
`--help` command can check that its command-line entry point imports. These checks
do not establish that a complete simulation has reproduced a published figure.

Package pins, historical tested versions, and newly validated environments must
be distinguished when reporting reproducibility. See the individual README for
the historical setup; installation on a different operating system or Python
version should be reported as a separate validation, not assumed from a command
alias alone.
