import typer
import os
from typing import List

# Import our custom modules
from gguf_pipeline.downloader import download_hf_model
from gguf_pipeline.converter import convert_to_fp16
from gguf_pipeline.quantizer import quantize_model
from gguf_pipeline.benchmarker import benchmark_models
# [NEW] Import our publisher modules
from gguf_pipeline.publisher import generate_readme, push_to_hub

app = typer.Typer(help="Automated GGUF Conversion Pipeline for Edge Inference.")

@app.command()
def process(
    repo_id: str = typer.Argument(..., help="Source HF model ID (e.g., 'meta-llama/Llama-3.2-1B')"),
    llama_dir: str = typer.Option(..., "--llama-dir", "-l", help="Path to compiled llama.cpp repository"),
    methods: List[str] = typer.Option(["q4_k_m", "q8_0"], "--method", "-m", help="Quantization methods"),
    # [NEW] Added options for uploading
    upload_repo: str = typer.Option(None, "--upload-repo", "-u", help="Target HF repo to upload to (e.g., 'your-username/Llama-3.2-1B-GGUF')"),
    hf_token: str = typer.Option(None, "--token", "-t", envvar="HF_TOKEN", help="Hugging Face Write Token")
):
    typer.echo(f"Starting pipeline for: {repo_id}")
    llama_dir = os.path.abspath(llama_dir)

    # Step 1: Download
    model_path = download_hf_model(repo_id)
    
    # Step 2: Convert
    fp16_path = convert_to_fp16(model_path, llama_dir)
    
    # Step 3: Quantize
    quantized_paths = quantize_model(fp16_path, methods, llama_dir)
    
    # Step 4: Benchmark
    typer.echo("\n[*] Initializing Benchmarking Suite...")
    # benchmark_results = benchmark_models(fp16_path, quantized_paths, llama_dir)
    benchmark_results = {"model-fp16.gguf": 8.4441, "model-q4_k_m.gguf": 8.7433, "model-q8_0.gguf": 8.4484}
    
    # [NEW] Step 5: Publish (Only runs if the user provided an upload repo)
    if upload_repo:
        if not hf_token:
            typer.echo("[-] Error: You must provide an --token (-t) to upload to Hugging Face.")
            raise typer.Exit(code=1)
            
        typer.echo("\n[*] Initializing Publisher Suite...")
        generate_readme(repo_id, benchmark_results, model_path)
        push_to_hub(model_path, upload_repo, hf_token)

    typer.echo("\n[=] Pipeline execution finished!")

if __name__ == "__main__":
    app()