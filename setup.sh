set -e

if [ -d ".venv" ]; then
    echo "Activating existing virtual environment..."
    source .venv/bin/activate
else
    echo "Creating new virtual environment..."
    uv venv --python 3.12
    sleep 1
    source .venv/bin/activate
fi

uv pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1
uv pip install flash-attn --no-build-isolation
uv pip install transformers