#!/usr/bin/env python3
"""
Script to fix dependency conflicts
"""

import subprocess
import sys

def run_command(command):
    """Run command and return success status"""
    try:
        subprocess.run(command, shell=True, check=True)
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    print("🔧 Fixing dependency conflicts...")
    print("=" * 50)
    
    # Step 1: Uninstall problematic packages
    print("\n1. Removing conflicting packages...")
    packages_to_remove = [
        "transformers",
        "sentence-transformers",
        "huggingface-hub",
        "accelerate",
        "chromadb"
    ]
    
    for package in packages_to_remove:
        print(f"   Removing {package}...")
        run_command(f"pip uninstall -y {package}")
    
    # Step 2: Clear pip cache
    print("\n2. Clearing pip cache...")
    run_command("pip cache purge")
    
    # Step 3: Install specific compatible versions
    print("\n3. Installing compatible versions...")
    
    # Install in specific order to avoid conflicts
    install_commands = [
        "pip install huggingface-hub==0.17.3",
        "pip install transformers==4.34.1",
        "pip install sentence-transformers==2.2.2",
        "pip install accelerate==0.23.0",
        "pip install chromadb==0.4.15",
        "pip install tokenizers==0.14.1"  # Sometimes needed for compatibility
    ]
    
    for cmd in install_commands:
        print(f"\n   Running: {cmd}")
        if not run_command(cmd):
            print(f"   ⚠️  Warning: {cmd} failed, continuing...")
    
    # Step 4: Verify installation
    print("\n4. Verifying installation...")
    try:
        import transformers
        import sentence_transformers
        import chromadb
        import huggingface_hub
        
        print("✅ All packages imported successfully!")
        print(f"   - transformers: {transformers.__version__}")
        print(f"   - sentence-transformers: {sentence_transformers.__version__}")
        print(f"   - huggingface-hub: {huggingface_hub.__version__}")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    
    print("\n✨ Dependencies fixed successfully!")
    print("\nYou can now run the setup script again or start the application.")
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)