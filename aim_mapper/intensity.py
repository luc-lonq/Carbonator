"""Intensity model: at each grid step, should the jumps be big or small, and is it a kiai?"""
import numpy as np
import torch
from torch import nn

from .rhythm import dilated_filters

LEVEL, SPREAD = 315, 65   # average jump size and its variation in a typical map of the dataset, in px
# jump size in this typical map, from the calmest passage (0) to the most intense (1)
RANKS, PROFILE = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1], [159, 199, 225, 270, 320, 363, 389, 403, 433]

CALM, NORMAL, BUILDUP, KIAI = range(4)   # types of section


class IntensityModel(nn.Module):
    """Hears the same thing as the rhythm model, and returns two numbers per step: the intensity (0 = average of the song), and the kiai (positive = yes)."""
    def __init__(self, n_input=203, width=128):
        super().__init__()
        self.input = nn.Linear(n_input, width)
        self.encoder = dilated_filters(width, 0.3)
        self.output = nn.Linear(width, 2)

    def forward(self, x):
        h = self.input(x).transpose(1, 2)
        for block in self.encoder:
            h = h + block(h)
        return self.output(h.transpose(1, 2))


@torch.no_grad()
def listen(model, x):
    """(intensity, kiai probability) at each step."""
    z = model(torch.as_tensor(x)[None].to(model.output.weight.device))[0].cpu()
    return z[:, 0].numpy(), z[:, 1].sigmoid().numpy()


def to_jump_sizes(z, profile=PROFILE):
    """Wanted jump size (px) for each note, from the intensity z of these notes.
    profile: jump size at each of the RANKS, the same for all notes or one row per note.

    Only the ranking matters: even in a calm song, the least calm passage gets the biggest jumps."""
    rank = z.argsort().argsort() / max(len(z) - 1, 1)
    return np.array([np.interp(r, RANKS, p) for r, p in zip(rank, np.broadcast_to(profile, (len(z), len(RANKS))))])


def label_sections(z, kiai, section):
    """Type of each section of the song. section: section number of each step (0, 1, 2...)."""
    mean = lambda v: np.bincount(section, v) / np.bincount(section)
    z, kiai = mean(z), mean(kiai)
    types = np.where(z <= np.quantile(z, 0.25), CALM, NORMAL)
    # kiai: the sections where it is the most likely; at least one, and at most half of the song
    strong = kiai >= min(max(0.5, np.median(kiai)), kiai.max())
    neighbours = np.convolve(np.pad(strong.astype(int), 1, "edge"), [1, 1, 1], "valid")
    strong = neighbours >= 2 if (neighbours >= 2).any() else strong   # no lone kiai section, and no one-section hole in a kiai
    types[strong] = KIAI
    types[:-1][strong[1:] & ~strong[:-1]] = BUILDUP   # the section just before a kiai
    return types
