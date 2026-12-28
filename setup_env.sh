# Used by the .command files: finds Python and prepares the folder .venv with exactly the packages named in requirements.lock.
export PYTHONUTF8=1
export PYTHONPATH="$PWD/src"
TC_PYTHON="$PWD/.venv/bin/python"

ready() {
    cmp -s requirements.lock .venv/requirements.lock &&
        "$TC_PYTHON" -c "import numpy, scipy, pyarrow, requests, sklearn, yaml, threadpoolctl" >/dev/null 2>&1
}

find_python() {
    for p in python3.13 /opt/homebrew/bin/python3.13 /usr/local/bin/python3.13 \
        /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 python3 \
        "$HOME/anaconda3/bin/python3" "$HOME/miniconda3/bin/python3" /opt/anaconda3/bin/python3 /opt/miniconda3/bin/python3; do
        if "$p" -c "import sys, ssl, venv; sys.exit(sys.version_info[:2] != (3, 13))" >/dev/null 2>&1; then
            PY="$p"
            return 0
        fi
    done
    return 1
}

prepare() {
    ready && return 0
    if ! find_python; then
        echo
        echo "  Python 3.13 was not found. A newer one does not fit the packages this program is tested with."
        echo "  It can stand beside any other Python."
        echo "  Take the newest 3.13 from https://www.python.org/downloads/macos/ and then start this file again."
        echo "  With Homebrew this line does the same:  brew install python@3.13"
        echo
        return 1
    fi
    echo
    echo "  Setting up. This needs the internet and takes a few minutes, only the first time."
    echo "  Please leave this window open."
    echo
    if "$PY" -m venv --clear .venv >setup_log.txt 2>&1 &&
        "$TC_PYTHON" -m pip install --disable-pip-version-check --require-hashes --only-binary :all: -r requirements.lock >>setup_log.txt 2>&1; then
        cp requirements.lock .venv/requirements.lock
        return 0
    fi
    cat setup_log.txt
    echo
    echo "  The setup did not finish. The reason is in the lines above and in setup_log.txt."
    echo "  If it is about a connection, check the internet and start this file again."
    echo
    return 1
}

# The Mac stays awake as long as the program runs. A closed lid still sends it to sleep.
run() {
    if prepare; then
        if command -v caffeinate >/dev/null 2>&1; then
            caffeinate -i "$TC_PYTHON" -m truthchecker "$@"
        else
            "$TC_PYTHON" -m truthchecker "$@"
        fi
    fi
    echo
    read -r -p "Press Enter to continue . . . " _
}
