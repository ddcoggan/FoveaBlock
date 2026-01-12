# MagnifEYE

This repository contains the MagnifEYE neural network module, a DNN 
front-end designed to capture differences in early visual processing across 
central and peripheral vision in the human visual system. Specifically, the 
convolutional layer implements the decreasing receptive field size and 
increasing cortical magnification and visual acuity towards the center of 
fixation, based on a log-eccentricity function.

## Features
- **Cortical magnification**: MagnifEYE has higher sampling densities at the 
  center of the gaze, mimicking the cortical magnification of central 
  vision in early visual procssing in humans. Below is a comparison between 
  a standard CNN first layer versus MagnifEYE. The top row shows the 
  sampling locations in image space, and the bottom row illustrates the 
  resulting magnification of central vision in the feature maps.

![](plots/figures/sampling_lattice.png)

- **Receptive field size and visual acuity**: At more peripheral 
  sampling locations, receptive field sizes increase and visual acuity 
  decreases, akin to human vision. These are both achieved by dilating the convolutional kernels 
  according to their eccentricity. Below, the left plot divides the sampling 
  locations into different eccentricity bands, which determines the 
  dilation factor of a convolutional kernel centered at each location. The 
  dilation factors are visualized on the right, where each grid 
  represents a convolutional kernel and colored cells indicate pixels 
  which are sampled from. This shows how increasing the dilation factor both
  reduces visual acuity and increases receptive field size.

![](plots/figures/dilation_factors.png)

- **Flexible configuration**: Users can turn on/off cortical magnification 
  and dilation independently, if desired. It is also straightforward to 
  adjust the output feature map size, kernel size, and other factors to 
  accommodate your own DNN back-end.