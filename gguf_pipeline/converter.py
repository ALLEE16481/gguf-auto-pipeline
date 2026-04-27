import subprocess
import os
import sys

def convert_to_fp16(model_path: str, llama_cpp_dir: str) -> str:
    print("[*] Starting FP16 GGUF conversion...")
    script_path = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    
    if not os.path.exists(script_path):
        print(f"[-] FATAL: Conversion script not found at {script_path}")
        raise SystemExit(1)

    output_file = os.path.join(model_path, "model-fp16.gguf")
    
    # Windows fix: sys.executable forces Windows to use your actual Python installation
    command = [
        sys.executable, script_path,
        model_path,
        "--outfile", output_file,
        "--outtype", "f16"
    ]

    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        print(f"[+] FP16 conversion successful: {output_file}")
        return output_file
    except subprocess.CalledProcessError as e:
        print(f"[-] FATAL: Conversion failed.\n{e.stderr}")
        raise SystemExit(1)