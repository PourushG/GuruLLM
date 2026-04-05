"""
Setup script for Gita Guru LLM
Run this after cloning to set up the project.

Usage:
    python setup_project.py
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd: str, description: str):
    """Run a command and handle errors."""
    print(f"\n{'='*50}")
    print(f"📦 {description}")
    print(f"{'='*50}")
    print(f"Running: {cmd}\n")
    
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0:
        print(f"⚠️ Warning: {description} may have had issues")
    else:
        print(f"✓ {description} completed")
    
    return result.returncode == 0


def main():
    print("\n" + "="*60)
    print("🙏 GITA GURU LLM - PROJECT SETUP")
    print("="*60)
    
    project_root = Path(__file__).parent
    
    # Step 1: Create virtual environment (optional)
    print("\n📍 Step 1: Virtual Environment")
    print("(Recommended but optional - skip if you have one)")
    
    response = input("Create virtual environment? (y/n): ").lower()
    if response == 'y':
        run_command("python -m venv venv", "Creating virtual environment")
        
        # Determine activation command based on OS
        if sys.platform == "win32":
            print("\n⚡ To activate: .\\venv\\Scripts\\activate")
        else:
            print("\n⚡ To activate: source venv/bin/activate")
        
        print("After activating, run this script again.")
        return
    
    # Step 2: Install dependencies
    print("\n📍 Step 2: Installing Dependencies")
    run_command("pip install -r requirements.txt", "Installing Python packages")
    
    # Step 3: Collect Gita data
    print("\n📍 Step 3: Collecting Gita Data")
    run_command(
        f"python {project_root / 'src' / 'data_processing' / 'collect_gita_data.py'}",
        "Downloading Bhagavad Gita data"
    )
    
    # Step 4: Build vector store
    print("\n📍 Step 4: Building Vector Store")
    run_command(
        f"python {project_root / 'src' / 'rag' / 'build_vector_store.py'}",
        "Creating embeddings and vector database"
    )
    
    # Step 5: Generate training data
    print("\n📍 Step 5: Generating Training Data")
    run_command(
        f"python {project_root / 'src' / 'data_processing' / 'generate_training_data.py'}",
        "Creating training examples"
    )
    
    # Done!
    print("\n" + "="*60)
    print("✓ SETUP COMPLETE!")
    print("="*60)
    
    print("\n🚀 Next Steps:")
    print("\n1. Test the RAG pipeline (no GPU needed):")
    print("   python src/rag/retriever.py")
    
    print("\n2. Run the web app (mock model, no GPU):")
    print("   USE_MOCK=true python app/gradio_app.py")
    
    print("\n3. For fine-tuning (requires GPU):")
    print("   python src/training/train_lora.py")
    
    print("\n4. Run with real model (requires GPU + model download):")
    print("   USE_MOCK=false python app/gradio_app.py")
    
    print("\n🙏 May your journey be blessed!")


if __name__ == "__main__":
    main()
