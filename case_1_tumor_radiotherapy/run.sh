mkdir -p data results
tar -xf dataset_SF.tar.xz -C data
tar -xf dataset_Ct.tar.xz -C data
python3 preprocess.py

for seed in 0 1 2 3 4; do
    python3 train_dre.py $seed
    python3 evaluate_dre.py results/dre_seed$seed
    python3 train_single_latent_state.py $seed
    JAX_PLATFORMS=cpu python3 train_sindy.py $seed
    python3 train_pod_node.py $seed
done

for epochs in 101 201 301 501; do
    for seed in 0 1 2 3 4; do
        python3 train_dre.py $seed $epochs
        python3 evaluate_dre.py results/epochs_${epochs}_seed$seed
    done
done

python3 measure_online_time.py
python3 check_hypotheses.py | tee results/hypotheses.txt
python3 summarize_results.py | tee results/summary.txt
python3 plot_figures.py
