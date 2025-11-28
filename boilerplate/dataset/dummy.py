from typing import Any, Dict

import torch
from torch.utils.data import Dataset


class DummyDataset(Dataset):
    """Replace this with your actual dataset."""
    def __init__(self, size: int = 1000) -> None:
        self.size = size
    
    def __len__(self) -> int:
        return self.size
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Replace with actual data loading
        return {
            'input_ids': torch.randint(0, 1000, (512,)),
            'attention_mask': torch.ones(512),
            'labels': torch.randint(0, 2, (1,)).item()
        }

