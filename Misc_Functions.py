import torch
import numpy as np
import gc
import plotly.graph_objects as go
import matplotlib.pyplot as plt

def generate_solenoid_points(length_z, radius_r, num_windings, current_strength, num_segments_per_winding=100):
    """
    Generates points for a solenoid represented as small wire segments.
    
    Parameters:
        length_z (float): Length of the solenoid along the z-axis. [mm]
        radius_r (float): Radius of the solenoid. [mm]
        num_windings (int): Number of windings in the solenoid.
        current_strength (float): Current strength (A) through each segment.
        num_segments_per_winding (int): Number of segments per winding.
        
    Returns:
        torch.Tensor: Tensor of shape [S, 3, 3] representing the solenoid segments.
    """
    # Total number of segments
    total_segments = num_windings * num_segments_per_winding
    
    # Initialize tensor to store segment data
    solenoid_segments = torch.zeros((total_segments, 3, 3))
    
    # Angular increment per segment (in radians)
    theta_increment = 2 * np.pi / num_segments_per_winding
    
    # Z increment per winding
    z_increment = length_z / (num_windings * num_segments_per_winding)

    #Centering
    z_offset = length_z / 2
    
    for i in range(total_segments):
        # Compute start and end points of each segment
        theta_start = i * theta_increment
        theta_end = (i + 1) * theta_increment
        
        z_start = i * z_increment - z_offset
        z_end = (i + 1) * z_increment - z_offset
        
        # Start and end coordinates of the segment
        x_start = radius_r * np.cos(theta_start)
        y_start = radius_r * np.sin(theta_start)
        
        x_end = radius_r * np.cos(theta_end)
        y_end = radius_r * np.sin(theta_end)
        
        # Fill the tensor with start, end coordinates, and current strength
        solenoid_segments[i, 0, :] = torch.tensor([x_start, y_start, z_start])
        solenoid_segments[i, 1, :] = torch.tensor([x_end, y_end, z_end])
        solenoid_segments[i, 2, :] = torch.tensor([current_strength, 0.0, 0.0])  # Current strength in x-direction
        
    return solenoid_segments

def v_from_lam(lam):
    """
    Takes wavelength in Å and returns v in m/s
     """
    return 6.626e-34 / (lam*1e-10*1.67e-27)

def lam_from_v(v): 
    """
    takes v in m/s and returns wavelength in Å
    """
    return 6.626e-34 / (v*1e-10*1.67e-27)


import magpylib as magpy
def plot_B_magnet(voxel_grid,grid,magnet=None, floor=1e-3,roof=3, step=3, W=[1, 1, 1]):
    """
    3D plotting function for magnetic field specifically of the permanent magnet simulations. (Quite niche)
    voxel_grid is the magnetic voxel field of dimensions [Nx,Ny,Nz,3]
    Grid is just the coordinates for everything.
    magnet is the magpy magnet.
    Step is for compressing the size of the plot (skips to ever N'th index)
    W is a weight for x,y,z component of the magnetic field, in case only Bx should be plotted etc do W=[1,0,0]
    """
    voxel_grid = voxel_grid[::step, ::step, ::step, :]
    grid = grid[::step, ::step, ::step, :]
    # Get dimensions
    x_dim, y_dim, z_dim, _ = voxel_grid.shape
    x = grid[:,:,:,0]
    y = grid[:,:,:,1]
    z = grid[:,:,:,2]
    
    # Extract vector components
    u = voxel_grid[:, :, :, 0] * W[0]
    v = voxel_grid[:, :, :, 1] * W[1]
    w = voxel_grid[:, :, :, 2] * W[2]
    
    # Calculate magnitudes and filter
    magnitude = np.sqrt(u**2 + v**2 + w**2)
    non_zero_indices = (magnitude > floor) & (magnitude < roof)
    # Create the figure
    fig = go.Figure()

    # Add the vector field as cones
    quiver = go.Cone(
        x=x[non_zero_indices],
        y=y[non_zero_indices],
        z=z[non_zero_indices],
        u=u[non_zero_indices],
        v=v[non_zero_indices],
        w=w[non_zero_indices],
        colorscale='Jet',
        sizemode='absolute',
        sizeref=2 * np.max(magnitude) / 2,
        showscale=True,
        name='Vector Field'
    )

    fig = go.Figure(data=[quiver])
    if magnet is not None:
        magpy.show(magnet, backend="plotly",canvas=fig)
    
    # Set layout
    fig.update_layout(
        width=1000,
        height=800,
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
        ),
        title="Voxel Grid Vector Field",
        showlegend=True
    )
    
    fig.show()