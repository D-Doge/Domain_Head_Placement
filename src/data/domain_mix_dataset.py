from torch.utils.data import Dataset

class InterleaveDomains(Dataset):
    """Round-robin across K datasets, oversampling smaller ones; adds domain_id if missing."""
    def __init__(self, *datasets):
        assert len(datasets) >= 2
        self.datasets = list(datasets)
        self.K = len(self.datasets)
        self.max_len = max(len(d) for d in self.datasets)
        self._len = self.max_len * self.K

    def __len__(self): return self._len

    def __getitem__(self, i):
        k = i % self.K
        j = (i // self.K) % len(self.datasets[k])
        sample = self.datasets[k][j]
        if "domain_id" not in sample:
            sample["domain_id"] = k
        return sample
