#!/usr/bin/env bash
set -euo pipefail
. /etc/os-release
if [[ "${ID:-}" != ubuntu || "${VERSION_ID:-}" != 24.04 ]]; then
    echo 'Use Ubuntu 24.04 for the guided Python installation. Advanced setup can use another existing Python 3.12 environment.'
    read -r -p 'Press Enter to close.'
    exit 1
fi
echo 'Preparing Python 3.12 for Rosales. Ubuntu may ask for your Linux password.'
sudo apt update
sudo apt install -y python3.12 python3.12-venv
python3.12 --version
echo 'Python is ready. Return to Rosales and click Check computer.'
read -r -p 'Press Enter to close.'
