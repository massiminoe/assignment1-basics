"""
Run Modal from here.
"""

import multiprocessing as mp

import modal

import tokenizer_experiments

app = modal.App("cs336-train-bpe")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("tqdm")
    .uv_pip_install("regex")
    .add_local_python_source("common", "tokenizer", "tokenizer_experiments")
)
volume = modal.Volume.from_name("cs336")


@app.function(
    image=image,
    volumes={"/cs336": volume},
    cpu=2,
    memory=2**15,  # 32 GiB
    timeout=12 * 60 * 60,  # 12 hours
)
def run_bpe_training():

    ctx = mp.get_context("spawn")

    kwargs = {
        # "input_path":"/cs336/data/owt_valid.txt",
        "input_path": "/cs336/data/owt_train.txt",
        # "input_path":"/cs336/data/TinyStoriesV2-GPT4-valid.txt",
        # "input_path":"/cs336/data/TinyStoriesV2-GPT4-train.txt",
        "vocab_size": 32000,
        "special_tokens": ["<|endoftext|>"],
    }
    p = ctx.Process(target=tokenizer_experiments.train_and_save_bpe, kwargs=kwargs)
    p.start()
    p.join()
    
    if p.exitcode != 0:
        raise Exception(f"Failed in child process with exit code {p.exitcode}")


@app.local_entrypoint()
def main():
    run_bpe_training.remote()
