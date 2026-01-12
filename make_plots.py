
import math
from collections import OrderedDict
from torch import nn
import torch.nn.functional as F
from argparse import Namespace
import numpy as np
from itertools import product as itp
from PIL import Image
import os
import os.path as op
import requests
import torch
from torchvision.io import read_image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib.cm
import time

from magnifeye_block import MagnifEyeBlock, Identity

non_fovea = torch.nn.Sequential(OrderedDict(
    [('conv', nn.Conv2d(3, 64, 7, stride=2, bias=False)),
     ('norm', nn.BatchNorm2d(64)), ('nonlin', nn.ReLU(inplace=True)),
     ('output', Identity())]))

test_input = torch.rand(8, 3, 224, 224)
start = time.time()
test_output = non_fovea(test_input)
stop = time.time()
print(f'Non-foveal forward pass took {stop - start:.4f} seconds')

os.makedirs('plots', exist_ok=True)
os.chdir('plots')

# get and save sample input image
if not op.isfile('sample_image.png'):
    url = 'https://www.gstatic.com/webp/gallery/5.jpg'
    image = (
        Image.open(requests.get(url, stream=True).raw).convert('L').resize(
            (224, 224)))
    image.save(f'sample_image.png')
else:
    image = Image.open('sample_image.png').convert('L')

# plot eccentricity map
fovea = MagnifEyeBlock()
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(fovea.eccs, cmap='viridis')
ax.axis('off')
plt.tight_layout()
fig.savefig(f'eccentricity.png', dpi=300)
plt.close()

# plot log eccentricity map
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(fovea.log_eccs, cmap='viridis')
ax.axis('off')
plt.tight_layout()
fig.savefig(f'log_eccentricity.png', dpi=300)
plt.close()

# plot kernels with dilation factors
os.makedirs('kernels', exist_ok=True)
num_dils = fovea.dils.max()
cols = [matplotlib.cm.viridis.colors[int(i)] for i in
        np.linspace(0, 255, num_dils)]
for dil in range(num_dils):
    col = cols[dil]
    kernel_size = 7 + 6 * dil
    kernel_ls = torch.linspace(0, kernel_size - 1, 7)
    kernel_grid = torch.meshgrid(kernel_ls, kernel_ls, indexing='ij')
    fig, ax = plt.subplots(figsize=(kernel_size / 12, kernel_size / 12))
    ax.set_xlim(0, kernel_size)
    ax.set_ylim(0, kernel_size)
    for i in range(kernel_size):
        plt.axvline(x=i, color='k', lw=.5, clip_on=False)
        plt.axhline(y=i, color='k', lw=.5, clip_on=False)
    plt.axvline(x=kernel_size, color='k', lw=.5, clip_on=False)
    plt.axhline(y=kernel_size, color='k', lw=.5, clip_on=False)
    ax.axis('off')
    # fill square with color at kernel locations
    for i, j in zip(kernel_grid[0].flatten(), kernel_grid[1].flatten()):
        rect = plt.Rectangle((i, j), 1, 1, color=col)
        ax.add_patch(rect)
    plt.tight_layout()
    fig.savefig(f'kernels/dil-{dil+1}.png', dpi=300)
    plt.close()

# plot blank kernel
fig, ax = plt.subplots(figsize=(1, 1))
ax.set_xlim(0, 7)
ax.set_ylim(0, 7)
for i in range(7):
    plt.axvline(x=i, color='k', lw=.5, clip_on=False)
    plt.axhline(y=i, color='k', lw=.5, clip_on=False)
plt.axvline(x=7, color='k', lw=.5, clip_on=False)
plt.axhline(y=7, color='k', lw=.5, clip_on=False)
ax.axis('off')
plt.tight_layout()
fig.savefig(f'kernels/dil-2_blank.png', dpi=300)
plt.close()

# analyse foveal block with and without dilation and log lattice
for dilate, log_lattice in itp([True, False], [True, False]):

    fovea = MagnifEyeBlock(dilate=dilate, log_lattice=log_lattice)
    start = time.time()
    test_output = fovea(test_input)
    stop = time.time()
    print(f'FovealBlock (dilation: {dilate}, log_lattice: {log_lattice}) '
          f'forward pass took {stop - start:.4f} seconds')

    plot_dir = f'dilate-{dilate}_log-lattice-{log_lattice}'
    os.makedirs(plot_dir, exist_ok=True)

    # plot discrete dilation factors
    num_dils = fovea.dils.max()
    cols = [matplotlib.cm.viridis.colors[int(i)] for i in
            np.linspace(0, 255, num_dils)]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(fovea.dils, cmap='viridis')
    ax.axis('off')
    for c, col in enumerate(cols):
        ax.scatter([], [], color=col, label=c + 1)
    ax.legend(title='Dilation factor', bbox_to_anchor=(1, 1.1),
        loc='upper left', frameon=False)
    plt.tight_layout()
    fig.savefig(f'{plot_dir}/dilation_factors.png', dpi=300)
    plt.close()

    # plot kernel centers colored by eccentricity in feature map
    fig, ax = plt.subplots(figsize=(5, 5))
    cm = matplotlib.cm.viridis.colors
    log_eccs_scaled = fovea.log_eccs / fovea.log_eccs.max() * 255
    ax.imshow(image, cmap='gray', alpha=.25)
    ax.scatter(x=fovea.centers_i.flatten(), y=fovea.centers_j.flatten(),
        s=1, c=[cm[int(i)] for i in log_eccs_scaled.flatten()])
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(f'{plot_dir}/kernel_centers.png', dpi=300)
    plt.close()

    # plot kernel centers colored by dilation factor
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image, cmap='gray', alpha=.25)
    ax.scatter(x=fovea.centers_i.flatten(), y=fovea.centers_j.flatten(),
        s=1, c=[cols[i - 1] for i in fovea.dils.flatten()])
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(f'{plot_dir}/kernel_centers_dilation.png', dpi=300)
    plt.close()

    # plot kernel centers without colormap
    fig, ax = plt.subplots(figsize=(5, 5))
    cm = matplotlib.cm.viridis.colors
    log_eccs_scaled = fovea.log_eccs / fovea.log_eccs.max() * 255
    ax.imshow(image, cmap='gray', alpha=.25)
    ax.scatter(x=fovea.centers_i.flatten(), y=fovea.centers_j.flatten(), s=1,
        c='r')
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(f'{plot_dir}/kernel_centers_basic.png', dpi=300)
    plt.close()

    """
    # plot linear kernel locations
    center = 112
    ls = torch.linspace(1, 224, 112)
    out_grid = torch.stack(torch.meshgrid(ls, ls, indexing='ij'), dim=0) - center
    angs = torch.atan2(out_grid[0], out_grid[1])
    eccs = out_grid.float().norm(dim=0)
    in_grid = torch.stack([eccs * torch.cos(angs),
                           eccs * torch.sin(angs)], dim=0)
    centers_i, centers_j = (
            in_grid / in_grid.max() * (center - .5) + center).int()
    eccs_scaled = eccs / eccs.max() * 255

    cm = matplotlib.cm.viridis.colors
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image, cmap='gray', alpha=.25)
    ax.scatter(x=centers_i.flatten(),
               y=centers_j.flatten(),
               s=1, c=[cm[int(i)] for i in eccs_scaled.flatten()])
    ax.axis('off')
    plt.tight_layout()
    fig.savefig('kernel_centers_linear.png', dpi=300)
    plt.close()
    """
