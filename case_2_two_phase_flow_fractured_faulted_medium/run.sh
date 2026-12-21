# PYTHON_FULL_ORDER_MODEL: see ../run_all.sh
mkdir -p results
$PYTHON_FULL_ORDER_MODEL full_order_model/generate_data.py
$PYTHON_FULL_ORDER_MODEL full_order_model/export_geometry.py

for seed in 0 1 2 3 4; do
    python3 train_dre.py $seed
    python3 train_free_latent_after_dre.py $seed
    python3 train_free_latent_only.py $seed
    python3 evaluate_dre.py results/dre_seed$seed
    python3 evaluate_dre.py results/dre_seed$seed/free_latent_after_dre
    python3 evaluate_dre.py results/free_latent_only_seed$seed
    JAX_PLATFORMS=cpu python3 train_sindy.py $seed
    python3 train_pod_node.py $seed
done

python3 measure_online_time.py
python3 check_hypotheses.py | tee results/hypotheses.txt
python3 summarize_results.py | tee results/summary.txt
python3 plot_figures.py
