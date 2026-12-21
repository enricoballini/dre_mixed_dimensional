#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export PATH=$PWD/venv/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHON_FULL_ORDER_MODEL=$PWD/venv_full_order_model/bin/python

(cd case_1_tumor_radiotherapy && bash -e run.sh)
(cd case_2_two_phase_flow_fractured_faulted_medium && bash -e run.sh)
