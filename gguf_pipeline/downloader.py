# Import the built-in OS module to handle directory creation and path routing
import os
# Import snapshot_download to fetch entire model repositories, not just single files
from huggingface_hub import snapshot_download

# Define the function signature with strict type hints for inputs and the return string
def download_hf_model(repo_id: str, base_dir: str = "./models") -> str:
    # Print a status message to the terminal so the user knows the process started
    print(f"[*] Initializing download for {repo_id}...")
    
    # Create an absolute path for the model directory, replacing '/' with '_' to avoid folder nesting errors
    model_dir = os.path.abspath(os.path.join(base_dir, repo_id.replace("/", "_")))
    
    # Tell the OS to create the directory; exist_ok=True prevents crashes if the folder is already there
    os.makedirs(model_dir, exist_ok=True)

    # Define a list of heavy, legacy file types to ignore to save bandwidth and storage
    # We prefer .safetensors, so we block standard PyTorch and MsgPack binaries
    ignore_patterns = ["*.bin", "*.pt", "*.pth", "*.msgpack"]

    # Open a try block to catch network errors or missing repositories
    try:
        # Call the Hugging Face API to download the repository to our local folder
        download_path = snapshot_download(
            # The target repository ID (e.g., meta-llama/Llama-3.2-1B)
            repo_id=repo_id,
            # The local destination directory we created above
            local_dir=model_dir,
            # Apply our filter to skip the massive, redundant .bin files
            ignore_patterns=ignore_patterns,
            # Disable symlinks so the actual files are downloaded, which llama.cpp requires
            local_dir_use_symlinks=False
        )
        # Print a success message confirming the final storage location
        print(f"[+] Download complete. Weights stored securely at: {download_path}")
        
        # Return the folder path so the next script in the pipeline knows where to look
        return download_path
        
    # Catch any exception (like a 404 error or a disconnected internet)
    except Exception as e:
        # Print a fatal error message displaying the exact failure reason
        print(f"[-] FATAL: Failed to download {repo_id}. Error: {e}")
        
        # Immediately kill the program with an error code (1) to prevent cascading failures
        raise SystemExit(1)