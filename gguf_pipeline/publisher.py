# Import os to handle file saving
import os
# Import HfApi to interact directly with Hugging Face servers
from huggingface_hub import HfApi
# Import Dict for type hinting our perplexity scores
from typing import Dict

def generate_readme(base_repo_id: str, benchmark_results: Dict[str, float], save_dir: str) -> str:
    """
    Dynamically generates a professional Markdown README with the benchmark scores.
    """
    print("[*] Generating auto-documentation (README.md)...")
    
    # Start building the markdown string
    readme_content = f"# Optimized GGUF Models for {base_repo_id}\n\n"
    readme_content += "This repository contains highly optimized, quantized GGUF models designed for offline-native and edge inference.\n\n"
    
    readme_content += "## 📊 Performance Benchmarks (Wikitext-2 Perplexity)\n"
    readme_content += "Lower perplexity (PPL) indicates better performance and less degradation.\n\n"
    
    # Create a Markdown table for the scores
    readme_content += "| Model File | Perplexity Score (PPL) |\n"
    readme_content += "| :--- | :--- |\n"
    
    # Loop through the results dictionary and add a row for each model
    for model_name, score in benchmark_results.items():
        # If the score is -1, it means the test crashed, so we mark it as N/A
        display_score = f"{score:.4f}" if score > 0 else "N/A (Test Failed)"
        readme_content += f"| `{model_name}` | {display_score} |\n"
        
    readme_content += "\n---\n*Auto-generated via the GGUF Conversion & Benchmarking Pipeline.*"

    # Define the path to save the README inside our model directory
    readme_path = os.path.join(save_dir, "README.md")
    
    # Open the file and write the markdown string into it
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
        
    print(f"[+] README generated successfully: {readme_path}")
    return readme_path


def push_to_hub(local_dir: str, target_repo_id: str, hf_token: str) -> None:
    """
    Uploads the entire folder (models + README) to a Hugging Face repository.
    """
    print(f"[*] Initiating upload to Hugging Face Hub: {target_repo_id}...")
    
    # Initialize the Hugging Face API client
    api = HfApi()
    
    try:
        # Create the repository if it doesn't exist yet
        # exist_ok=True prevents crashes if you are updating an existing repo
        api.create_repo(repo_id=target_repo_id, token=hf_token, exist_ok=True)
        
        # Upload the entire folder
        api.upload_folder(
            folder_path=local_dir,
            repo_id=target_repo_id,
            repo_type="model",
            token=hf_token
        )
        print(f"[=] SUCCESS! Pipeline complete. Models published to: https://huggingface.co/{target_repo_id}")
        
    except Exception as e:
        print(f"[-] FATAL: Failed to upload to Hugging Face Hub.\n{e}")
        raise SystemExit(1)