import subprocess
import os
from typing import List

def quantize_model(fp16_path: str, methods: List[str], llama_cpp_dir: str) -> List[str]:
    # Windows patch: Add .exe to the binary name
    exe = ".exe" if os.name == "nt" else ""
    quantize_bin = os.path.join(llama_cpp_dir, f"llama-quantize{exe}")
    
    if not os.path.exists(quantize_bin):
        print(f"[-] FATAL: llama-quantize binary not found at {quantize_bin}.")
        raise SystemExit(1)

    quantized_files = []
    base_dir = os.path.dirname(fp16_path)

    for method in methods:
        print(f"[*] Quantizing to {method.upper()}...")
        output_file = os.path.join(base_dir, f"model-{method}.gguf")
        
        command = [quantize_bin, fp16_path, output_file, method.upper()]
        
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            print(f"[+] Successfully generated: {output_file}")
            quantized_files.append(output_file)
        except subprocess.CalledProcessError as e:
            print(f"[-] ERROR: Failed to quantize to {method}.\n{e.stderr}")
            continue 
            
    return quantized_files