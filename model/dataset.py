import numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

class AgePairDataset(Dataset):
    def __init__(self, csv_path, root, split="train"):
        self.root = Path(root)
        df = pd.read_csv(csv_path)
        df = df[df["split"] == split]
        self.people = [g for _, g in df.groupby("person_id") if g["age"].nunique() >= 2]

    def __len__(self):
        return len(self.people)

    def _img(self, p):
        im = Image.open(self.root / p.replace("\\", "/")).convert("RGB").resize((256, 256))
        return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1

    def __getitem__(self, i):
        g = self.people[i]
        src = g.sample(1).iloc[0]
        tgt = g[g["age"] != src["age"]].sample(1).iloc[0]
        arc = torch.from_numpy(np.load(self.root / src["embedding_path"].replace("\\", "/"))).float()
        return self._img(src["full_path"]), self._img(tgt["full_path"]), arc, float(tgt["age"])