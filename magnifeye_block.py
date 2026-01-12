from torch import nn
import torch
import torch.nn.functional as F
from itertools import product as itp


class Identity(nn.Module):
    def forward(self, x):
        return x

class MagnifEyeBlock(nn.Module):
    """
    Fovea block is a convolution-batchnorm-relu block where the convolutional
    layer contains eccentricity-dependent sampling density, visual acuity,
    and receptive field size.
    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        kernel_size (int): size of convolutional kernel at center of vision
        image_size (int): size of input images (assumed square)
        log_lattice (bool): whether to use logarithmic density for
            sampling lattice
        dilate (bool): whether to use eccentricity-dependent dilation
        stride (int): average stride between lattice points. Results in an
            output featuremap of size image_size // stride.
        lattice_size (int): alternative to stride, if you only know the
            size of the output feature map that you want (overrides stride)
    """

    def __init__(self, in_channels=3, out_channels=64, kernel_size=7,
                 image_size=224, log_lattice=True, dilate=True, stride=2,
                 lattice_size=None):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.image_size = image_size
        self.log_lattice = log_lattice
        self.dilate = dilate
        assert stride or lattice_size, \
            'Either stride or lattice_size must be specified'
        if stride and lattice_size and stride * lattice_size != image_size:
            UserWarning ('Conflict between kwargs "stride" and "lattice_size", '
                  'using "lattice_size" to generate lattice')
        self.lattice_size = lattice_size or image_size // stride
        self.stride = image_size // self.lattice_size

        # layers
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              bias=False, padding=0)
        self.norm = nn.BatchNorm2d(out_channels)
        self.nonlin = nn.ReLU(inplace=True)
        self.output = Identity()

        # lattice
        center = image_size // 2
        ls = torch.linspace(-1, 1, self.lattice_size)
        out_grid = torch.stack(torch.meshgrid(ls, ls, indexing='ij'), dim=0)
        angs = torch.atan2(out_grid[0], out_grid[1])
        self.eccs = out_grid.float().norm(dim=0)
        self.log_eccs = torch.exp(self.eccs) - 1
        if not log_lattice:
            self.centers_i, self.centers_j = torch.meshgrid(
                [torch.arange(0, image_size, self.stride)] * 2)
        else:
            in_grid = torch.stack([self.log_eccs * torch.cos(angs),
                                   self.log_eccs * torch.sin(angs)], dim=0)
            self.centers_i, self.centers_j = (
                    in_grid / in_grid.max() * (center - .5) + center).int()

        # dilation (use log_eccs regardless of log_lattice for consistency)
        if dilate:
            self.dils = self.log_eccs.round().int() + 1
        else:
            self.dils = torch.ones_like(self.log_eccs, dtype=torch.int)
        self.padding = kernel_size // 2 * self.dils.max()

        # kernel unit locations relative to center each dilation factor
        self.base_locs = {
            dil: torch.arange(0, kernel_size * dil, dil) for dil in
            torch.arange(self.dils.min(), self.dils.max() + 1)}
        self.base_locs = {k.item(): v - v[len(v) // 2] for k, v in self.base_locs.items()}

        # precalculate image locations for unfolding
        self.locs_i = torch.empty(self.lattice_size, self.lattice_size,
                                  self.kernel_size, self.kernel_size,
                                  dtype=torch.int)
        self.locs_j = torch.empty(self.lattice_size, self.lattice_size,
                                  self.kernel_size, self.kernel_size,
                                  dtype=torch.int)
        for i, j in itp(range(self.lattice_size), range(self.lattice_size)):
            center_i = self.centers_i[i, j]
            center_j = self.centers_j[i, j]
            dil = self.dils[i, j]
            base_locs = self.base_locs[dil.item()]
            self.locs_i[i, j] = torch.stack([center_i + base_locs] *
                                            kernel_size)
            self.locs_j[i, j] = torch.stack([center_j + base_locs] *
                                            kernel_size).T

    def forward(self, inputs):
        f = self.unfold(inputs)
        f = self.conv(f)
        f = self.fold(f)
        f = self.norm(f)
        f = self.nonlin(f)
        f = self.output(f)
        return f

    def unfold(self, inputs):
        """
        Stacks up the input to each convolution operation
        along the batch dimension, following torch.tensor.unfold, and is
        equivalent to:
        f = F.pad(inputs, self.padding, * 4, value=.5)
        f_unfolded = torch.empty(inputs.shape[0], inputs.shape[1],
            self.lattice_size, self.lattice_size, self.kernel_size,
            self.kernel_size)
        for i, j in itp(range(self.lattice_size), range(self.lattice_size)):
            f_unfolded[:, :, i, j, :, :] = f[..., self.locs_i[i, j],
                                             self.locs_j[i, j]]
        return torch.movedim(f_unfolded, 1, 3).flatten(0, 2)
        """
        f = F.pad(inputs, (self.padding,) * 4, value=.5)
        f = f[..., self.locs_i, self.locs_j]
        f = torch.movedim(f, 1, 3).flatten(0, 2)
        return f

    def fold(self, inputs):
        """Folds the conv output into the feature map shape"""
        f = inputs.squeeze(-2, -1)
        f = f.unflatten(0, (-1, self.lattice_size, self.lattice_size))
        f = torch.movedim(f, 3, 1)
        return f


    
