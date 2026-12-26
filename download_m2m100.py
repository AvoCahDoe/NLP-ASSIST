import os
from huggingface_hub import snapshot_download

# Download M2M100 model
local_dir = snapshot_download(
    repo_id='facebook/m2m100_418M',
    cache_dir=os.path.join('storage', 'models', 'm2m100-418m')
)
print(f'M2M100 downloaded to: {local_dir}')