import glob, os, torch
os.environ["MALLOC_TRIM_THRESHOLD_"] = "65536"
from amdan_single_fast import load_and_validate_config, run_evaluation

yamls = sorted(glob.glob("/content/drive/MyDrive/AMDAN/*.yaml"))
print("Found YAML configs:", yamls)
cfg_path = [y for y in yamls if "fast" in y][0] if any("fast" in y for y in yamls) else yamls[0]
print("Using config:", cfg_path)

config = load_and_validate_config(cfg_path)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

run_evaluation(
    config=config,
    checkpoint_path="/content/drive/MyDrive/AMDAN/results/amdan_hdfs_full_gpu/best_model_epoch4.pt",
    out_dir="/content/drive/MyDrive/AMDAN/results/amdan_hdfs_full_gpu/eval_epoch4_gpu",
    device=device,
    collect_embeddings=True,
)
