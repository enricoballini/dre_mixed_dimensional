#!/usr/bin/env bash
# figures need LaTeX
set -e
cd "$(dirname "$0")"
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
python3.12 -m venv venv_full_order_model
venv_full_order_model/bin/pip install -r case_2_two_phase_flow_fractured_faulted_medium/full_order_model/requirements.txt
