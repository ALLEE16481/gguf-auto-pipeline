import os
import urllib.request
import subprocess
import re
from typing import List, Dict

def download_wikitext(save_dir: str = "./data") -> str:
    os.makedirs(save_dir, exist_ok=True)
    text_file_path = os.path.join(save_dir, "wikitext-2-raw.txt")
    
    if os.path.exists(text_file_path):
        print("[*] Wikitext dataset already exists locally. Skipping download.")
        return text_file_path
        
    print("[*] Downloading Wikitext-2 dataset for perplexity testing...")
    # Updated URL: Using a stable Hugging Face mirror since the GitHub link was deleted
    url = "https://huggingface.co/nisten/llama3-8b-instruct-32k-gguf/resolve/main/wiki.test.raw"
    
    try:
        # Added a User-Agent header so Hugging Face doesn't block the download
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(text_file_path, 'wb') as out_file:
            out_file.write(response.read())
            
        print(f"[+] Download complete: {text_file_path}")
        return text_file_path
    except Exception as e:
        print(f"[-] FATAL: Failed to download dataset. Error: {e}")
        raise SystemExit(1)

def measure_perplexity(model_path: str, dataset_path: str, llama_cpp_dir: str) -> float:
    print(f"[*] Running perplexity test for: {os.path.basename(model_path)}...")
    
    exe = ".exe" if os.name == "nt" else ""
    perplexity_bin = os.path.join(llama_cpp_dir, f"llama-perplexity{exe}")
    
    if not os.path.exists(perplexity_bin):
        print(f"[-] FATAL: llama-perplexity binary not found at {perplexity_bin}.")
        raise SystemExit(1)

    command = [
        perplexity_bin, 
        "-m", model_path, 
        "-f", dataset_path
    ]

    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        full_log = result.stdout + result.stderr
        match = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", full_log)
        
        if match:
            score = float(match.group(1))
            print(f"[+] Perplexity Score: {score}")
            return score
        else:
            print("[-] ERROR: Could not find the final perplexity score in the logs.")
            return -1.0
    except subprocess.CalledProcessError as e:
        print(f"[-] FATAL: Perplexity test crashed.\n{e.stderr}")
        return -1.0

def benchmark_models(fp16_path: str, quantized_paths: List[str], llama_cpp_dir: str) -> Dict[str, float]:
    print("\n[===] STARTING BENCHMARKING SUITE [===]")
    dataset_path = download_wikitext()
    results = {}
    
    baseline_score = measure_perplexity(fp16_path, dataset_path, llama_cpp_dir)
    results[os.path.basename(fp16_path)] = baseline_score
    
    for q_path in quantized_paths:
        score = measure_perplexity(q_path, dataset_path, llama_cpp_dir)
        results[os.path.basename(q_path)] = score
        
    print("\n[+] Benchmarking complete. Final Scores:")
    for model_name, ppl in results.items():
        print(f"    - {model_name}: {ppl}")
        
    return results