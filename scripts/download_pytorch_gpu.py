"""
Download and install PyTorch with CUDA support
"""
import subprocess
import sys
import os

def download_file(url, filename):
    """Download file using curl/wget"""
    print(f"Downloading {filename} from {url}...")
    try:
        # Try using curl (Windows 10+ has curl)
        result = subprocess.run(
            ['curl', '-L', '-o', filename, url],
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        if result.returncode == 0:
            print(f"✓ Downloaded {filename}")
            return True
        else:
            print(f"✗ Download failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def main():
    # PyTorch CUDA 12.1 wheel files
    base_url = "https://download.pytorch.org/whl/cu121"
    
    packages = [
        ("torch", "torch-2.5.1%2Bcu121-cp310-cp310-win_amd64.whl"),
        ("torchaudio", "torchaudio-2.5.1%2Bcu121-cp310-cp310-win_amd64.whl"),
    ]
    
    print("=" * 60)
    print("PyTorch GPU Installation Script")
    print("=" * 60)
    
    downloaded_files = []
    
    for name, filename in packages:
        url = f"{base_url}/{filename}"
        local_file = os.path.join(os.getcwd(), filename.replace('%2B', '+'))
        
        if os.path.exists(local_file):
            print(f"✓ {local_file} already exists, skipping download")
            downloaded_files.append(local_file)
        else:
            if download_file(url, local_file):
                downloaded_files.append(local_file)
            else:
                print(f"✗ Failed to download {name}")
                return False
    
    # Install downloaded packages
    print("\nInstalling packages...")
    for package_file in downloaded_files:
        print(f"Installing {package_file}...")
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', package_file, '--no-cache-dir'],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"✓ Installed {package_file}")
        else:
            print(f"✗ Install failed: {result.stderr}")
            return False
    
    # Verify installation
    print("\n" + "=" * 60)
    print("Verifying installation...")
    print("=" * 60)
    
    result = subprocess.run(
        [sys.executable, '-c', 
         'import torch; print(f"PyTorch: {torch.__version__}"); '
         'print(f"CUDA available: {torch.cuda.is_available()}"); '
         'if torch.cuda.is_available(): print(f"GPU: {torch.cuda.get_device_name(0)}")'],
        capture_output=True,
        text=True
    )
    print(result.stdout)
    
    if result.returncode == 0 and torch.cuda.is_available():
        print("\n✓ PyTorch GPU installation successful!")
        return True
    else:
        print("\n✗ CUDA not available, check installation")
        return False

if __name__ == "__main__":
    main()
