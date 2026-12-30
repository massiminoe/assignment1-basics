"""
Run Modal from here.
"""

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
    cpu=8,
    memory=2**17,  # 100 GiB
    # timeout=12 * 60 * 60,  # 12 hours
)
def run_bpe_training():
    tokenizer_experiments.train_and_save_bpe(
        input_path="/cs336/data/owt_valid.txt",
        # input_path="/cs336/data/TinyStoriesV2-GPT4-valid.txt",
        # input_path="/cs336/data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )


@app.local_entrypoint()
def main():
    run_bpe_training.remote()
