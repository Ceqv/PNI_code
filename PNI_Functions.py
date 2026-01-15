import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import torch.nn as nn
import torch.optim as optim
import tifffile as tiff
import skimage as ski
import subprocess
import gc
import plotly.graph_objects as go
import time as tt


#These sets up the GPU 
def Set_GPU(n=0, grad=True): #Sets GPU to GPU n (default 0)
    device = torch.device(f"cuda:{n}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    torch.set_default_device(device)
    if not grad:
        torch.set_grad_enabled(False)
    return device

def get_gpu_memory_map(): #Debug function to check memory
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,nounits,noheader'])
    result = result.decode('utf-8')
    gpu_memory = [x.split(',') for x in result.strip().split('\n')]
    gpu_memory_map = {i: {'used': int(used), 'total': int(total)} for i, (used, total) in enumerate(gpu_memory)}
    return gpu_memory_map

def print_memory_usage(): #Debug function to check memory
    gpu_memory_map = get_gpu_memory_map()

    for device_id, memory in gpu_memory_map.items():
        print(f"GPU {device_id}:")
        print(f"  Used Memory: {memory['used']} MB")
        print(f"  Total Memory: {memory['total']} MB")
        print(f"  Usage Percentage: {100 * memory['used'] / memory['total']:.2f}%")
        print()

#These are for plotting
import numpy as np
import matplotlib.pyplot as plt
import skimage
from ipywidgets import interact, IntSlider
def Dynplot(Img,clim=None,cmap="gray",Title=None,Title_comp=None,Tight=False,origin='upper'):
    '''Plots a slideable 3x3 plot of all polarization components XX,XY,XZ etc for each tomo angle. (A,9,Nx,Ny) format.
    Title_comp indicates title/label per components, Title instead per angle.
    Origin changes where (0,0) is, upper or lower left, can be a source of confusion.'''
    Img = Img*np.ones(1)
    mi = min(Img.flatten())
    ma = max(Img.flatten())
    def plot_image(idx):
        plt.figure(figsize=(12, 10))
        for i in range(9):
            plt.subplot(3,3,i+1)
            if clim==None:
                plt.imshow(Img[idx,i].T, cmap=cmap,clim=[mi,ma],origin=origin) #Notice that it plots the transposed image.
                plt.colorbar()
            else:
                plt.imshow(Img[idx,i].T, cmap=cmap,clim=clim,origin=origin)
                plt.colorbar()
            if Tight==True:
                plt.xticks([])  # Remove x-axis ticks
                plt.yticks([])  # Remove y-axis ticks
            if Title_comp !=None:
                plt.title(Title_comp[i])
            elif Title!=None:
                plt.title(Title[idx])
            else:
                plt.title(f'Projection #{idx}')
        #plt.axis('off')
        plt.show()
    N = len(Img[:,0,0])
    print(N)
    # Set up the interactive slider
    interact(plot_image, idx=IntSlider(min=0, max=N-1, step=1, value=0))

#Field plot med voxel structure plot
def plot_B(voxel_grid, floor=1e-3,roof=3, step=3, W=[1, 1, 1]):
    ''' 3D plot of a magnetic voxel grid shaped (Nx,Ny,Nz,3). 
    Floor and roof cuts off weak fields or outliers. 
    Step=n only plots every n'th voxel in each dimension
    W are weights for Bx,By,Bz if only one component is to be inspected.'''
    voxel_grid = voxel_grid[::step, ::step, ::step, :]

    # Get dimensions
    x_dim, y_dim, z_dim, _ = voxel_grid.shape
    x, y, z = np.meshgrid(np.arange(x_dim), np.arange(y_dim), np.arange(z_dim), indexing='ij')
    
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
    fig.add_trace(go.Cone(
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
    ))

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

#These are to create a B field from a list of wires

def CreateB(input_tensor,area=[[0,10,100],[0,10,100],[0,10,100]]):
    """
    Creates a field in T.
    input_tensor is a N x 3 x 3 matrix for I.
    I[i,0,:] is x,y,z coordinates for start of segment i in [mm]
    I[i,1,:] is x,y,z coordinates for end of segment i in [mm]
    I[i,2,0] is segment current strength in A, [i,2,1] and [i,2,2] are not used. 
    area is the dimensions of the voxel. It is a 3x3 matrix that goes d_min,d_max,N_voxels for (x,y,z) dimension.
    """
    Start_points = input_tensor[:,0,:]
    End_points = input_tensor[:,1,:]
    Current_List = input_tensor[:,2,0]
    # define range and step for each dimension
    x = torch.linspace(area[0,0],area[0,1],area[0,2])
    y = torch.linspace(area[1,0],area[1,1],area[1,2])
    z = torch.linspace(area[2,0],area[2,1],area[2,2])
    print("Pixel scale: ", (z[1] - z[0])," mm") #Prints so we can remember the pixel scale!
    # generate grid
    xx, yy, zz = torch.meshgrid(x, y, z)
    # reshape and stack to create a flat tensor, each row is a different observer position
    observers = torch.stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)), dim=1)
    total_B_field = current_line_field('B', observers, Current_List, Start_points, End_points)
    total_B_field = total_B_field.reshape(area[0,2],area[1,2],area[2,2],3)
    return total_B_field * 1e-3 #Since input units are mm then to get T for field and not mT we rescale. 

def check_field_input(field, function_name):
    #This function should probably check outliers, but here it is just skipped. 
    #Original version can be found at magpylib github. https://github.com/magpylib/magpylib
    #This is prooobably from version 4.
    # Add your own implementation of check_field_input function here.
    pass

def current_line_field(
    field: str,
    observers: torch.Tensor,
    current: torch.Tensor,
    segment_start: torch.Tensor,
    segment_end: torch.Tensor,
) -> torch.Tensor:
    """
    Pytorch modification of magpylibs current line field function.
    https://github.com/magpylib/magpylib
    The new version is probably this
    https://github.com/magpylib/magpylib/blob/main/src/magpylib/_src/fields/field_BH_polyline.py

    Copyright (c) 2022, Silicon Austria Labs, Magpylib Developers.
    All rights reserved.
    """
    bh = check_field_input(field, "current_line_field()")
    field_all = torch.zeros((len(observers), 3))
    for source_num in range(len(current)):
        p1 = segment_start[source_num].unsqueeze(0)
        p2 = segment_end[source_num].unsqueeze(0)
        po = observers
        
        norm_12 = torch.linalg.norm(p1 - p2, dim=1)
        p1 = (p1.T / norm_12).T
        p2 = (p2.T / norm_12).T
        po = (po.T / norm_12).T
        t = torch.sum((po - p1) * (p1 - p2), dim=1)
        p4 = p1 + (t * (p1 - p2).T).T

        norm_o4 = torch.linalg.norm(po - p4, dim=1)

        cros = torch.cross(p2 - p1, po - p4)
        norm_cros = torch.linalg.norm(cros, dim=1)
        eB = (cros.T / norm_cros).T

        norm_o1 = torch.linalg.norm(po - p1, dim=1)
        norm_o2 = torch.linalg.norm(po - p2, dim=1)
        norm_41 = torch.linalg.norm(p4 - p1, dim=1)
        norm_42 = torch.linalg.norm(p4 - p2, dim=1)
        sinTh1 = norm_41 / norm_o1
        sinTh2 = norm_42 / norm_o2

        mask2 = (norm_41 > 1) & (norm_41 > norm_42)
        deltaSin_mask2 = abs(sinTh1[mask2] - sinTh2[mask2])

        mask3 = (norm_42 > 1) & (norm_42 > norm_41)
        deltaSin_mask3 = abs(sinTh2[mask3] - sinTh1[mask3])

        mask4 = ~mask2 & ~mask3
        deltaSin_mask4 = abs(sinTh1[mask4] + sinTh2[mask4])

        deltaSin = torch.zeros_like(norm_o1)
        deltaSin[mask2] = deltaSin_mask2
        deltaSin[mask3] = deltaSin_mask3
        deltaSin[mask4] = deltaSin_mask4

        field = (deltaSin / norm_o4 * eB.T / norm_12 * current[source_num] / 10).T
        field_all += field

    if bh:
        return field_all

    return field_all * 10 / 4 / torch.pi



#These are for forward model
import torch
import numpy as np
import torchvision.transforms.functional as TF

def rotmat(axis, angle):
    """
    Generates a rotation matrix for a rotation with (angle) around the (axis)-axis, eg. "y"
    Purpose is to adjust Bx,By and Bz components according to the rotation. (Eg. a 90deg rotation around y Bx becomes Bz=
    """
    angle_rad = angle * (torch.pi / 180.0)
    if axis == 'x':
        return torch.tensor([
            [1, 0, 0],
            [0, torch.cos(angle_rad), -torch.sin(angle_rad)],
            [0, torch.sin(angle_rad), torch.cos(angle_rad)]
        ], dtype=torch.float32)
    elif axis == 'y':
        return torch.tensor([
            [torch.cos(angle_rad), 0, torch.sin(angle_rad)],
            [0, 1, 0],
            [-torch.sin(angle_rad), 0, torch.cos(angle_rad)]
        ], dtype=torch.float32)
    elif axis == 'z':
        return torch.tensor([
            [torch.cos(angle_rad), -torch.sin(angle_rad), 0],
            [torch.sin(angle_rad), torch.cos(angle_rad), 0],
            [0, 0, 1]
        ], dtype=torch.float32)
    else:
        raise ValueError("Invalid axis. Use 'x', 'y', or 'z'.")

def rotate_arb_axis(B, axis, angle,center=None):
    """This function rotates B around an arbitary axis, you can redefine center position, but it might vary
    It is probably best to leave the M,N,K units symmetric, at least in the plane rotating, not super convinced it wont mess up distances otherwise...
    """
    N, M, K, _ = B.shape
    if center is None:
        center = [K/2,N/2] #Center should be z,x not x,z... idk man.
        #B = torch.nn.functional.pad(B.clone(),(0,0,0,dz,0,0,0,dx))
    B_rotated = B.clone()
    for k in range(M):
        B_rotated[:, k, :, :] = TF.rotate(B[:, k, :, :].permute(2, 0, 1), angle=float(angle),center=center).permute(1, 2, 0)
    rotation_matrix = rotmat(axis, angle)
    B_rotated = torch.matmul(B_rotated, rotation_matrix)
    return B_rotated[:N,:M,:K]

def rotate_vectors(P, B, x):
    """Rotates vectors in P around B, P and B can be NxNx3 arrays. 
    x is maybe a bit misleadingly (pixel_scale / v * gamma), aka time spend in B"""
    B_norm = torch.norm(B, dim=-1, keepdim=True)
    B_norm = torch.where(B_norm == 0, torch.tensor(1e-8, dtype=B.dtype), B_norm)  # Avoid division by zero
    u = B / B_norm
    theta = x * B_norm
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)
    P_rot = P * cos_theta + torch.cross(u, P, dim=-1) * sin_theta + u * torch.sum(u * P, dim=-1, keepdim=True) * (1 - cos_theta)
    P_rotated = torch.where(B_norm.expand_as(P_rot) == 0, P, P_rot)
    return P_rotated

def PNI_experiment(B, v, pixel_scale):
    """
    Simulates a single PNI experiment given a voxel field B of dimensions M,N,K,3
    Works by initializing three M x N x 3 - matrixes Px, Py and Pz, loops through B and updates based on v and voxel size. 
    """
    M, N, K, _ = B.shape
    Px = torch.zeros((M, N, 3), dtype=torch.float32)
    Py = torch.zeros((M, N, 3), dtype=torch.float32)
    Pz = torch.zeros((M, N, 3), dtype=torch.float32)
    Px[:, :, 0] = 1
    Py[:, :, 1] = 1
    Pz[:, :, 2] = 1
    Px.requires_grad_(True)
    Py.requires_grad_(True)
    Pz.requires_grad_(True)
    gamma = -1.83247171 * 1e8
    x = pixel_scale / v * gamma
    for i in range(K):
        B_slice = B[:, :, i, :]
        Px = rotate_vectors(Px.clone(), B_slice, x)
        Py = rotate_vectors(Py.clone(), B_slice, x)
        Pz = rotate_vectors(Pz.clone(), B_slice, x)
    Pxx = Px[:, :, 0]
    Pxy = Px[:, :, 1]
    Pxz = Px[:, :, 2]
    Pyx = Py[:, :, 0]
    Pyy = Py[:, :, 1]
    Pyz = Py[:, :, 2]
    Pzx = Pz[:, :, 0]
    Pzy = Pz[:, :, 1]
    Pzz = Pz[:, :, 2]
    result = torch.stack([Pxx, Pxy, Pxz, Pyx, Pyy, Pyz, Pzx, Pzy, Pzz], dim=0)
    return result

def forward_model(Bf, angles, v_list, pixel_scale,weight=[1],center=None,mask=None):
    """
    Simulates a tomography ToF experiment, generating final summed polarimetric matrix for all (angles).
    Takes Bf (field), tomography angles, velocity and pixel scale as a base.
    Should ToF be wanted then characteristics of the beam can be mapped as a list of velocities V with corresponding weights w.
    Also center of rotation and mask if one wants to try that, although it is somewhat untested.  
    """
    N, M, K, _ = Bf.shape
    if type(v_list) is not list:
        v_list = [v_list]
    for w,v in enumerate(v_list):
        results_list = []
        axis = "y" #If changed from y you need to do some deeper changes to the code too probably.
    
        for angle in angles:
            B_rotated = rotate_arb_axis(Bf, axis, angle, center)
            result = PNI_experiment(B_rotated, v, pixel_scale)
            results_list.append(result.unsqueeze(0))  # Add a new dimension at the beginning
    
        results = torch.cat(results_list, dim=0)  # Concatenate along the new dimension
        try:
            final_results += results*weight[w]
        except:
            final_results = results*weight[w]
    remove_indices = []
    if mask==None:
        mask = torch.ones_like(final_results, dtype=torch.bool)
    final_results = final_results * mask
    return final_results


#These functions are for reconstructing polarimetric tomography via Filtered Back projection and the sinogram method.
#They are a bit sloppy coded so they don't really work because of GPU mismatches quite often...
#A workaround is just copy pasting the code into the notebook, then it works usually. 

def Convert_to_sinogram(P_list,Angle_list,Lam,Pixel_scale):
    P_List = torch.from_numpy(P_list)
    Ang,d,X,Y = P_list.shape
    Binogram = torch.zeros((Ang,3,X,Y))
    mn = 1.675*1e-27
    h = 6.626 * 1e-34
    gamma = -1.83247171*1e8
    c = gamma * mn / (h)
    print(c)
    for i,P in enumerate(P_List):
        theta = torch.arccos((P[0]+P[4]+P[8]-1)/2)
        a = 2*torch.sin(theta)
        RBX = -theta/(c*Lam*1e-10*Pixel_scale)*(P[7]-P[5])/a
        RBY = -theta/(c*Lam*1e-10*Pixel_scale)*(P[2]-P[6])/a
        RBZ = -theta/(c*Lam*1e-10*Pixel_scale)*(P[3]-P[1])/a
        RB = torch.stack((RBX,RBY,RBZ),axis=-1)
        #RB = RB.permute(2,0,1)
        RB = torch.matmul(RB,rotmat('y',-Angle_list[i])).permute(2,0,1)
        Binogram[i] = RB
        Binogram = torch.where(torch.isfinite(Binogram),Binogram,0)
    return Binogram.cpu().detach().numpy()

def Recon_FBP(Data,Angles,Å,pixel_scale):
    Binogram = Convert_to_sinogram(Data,Angles,Å,pixel_scale)
    A,p,N,M = Data.shape
    ThingyX = np.zeros((N,N,N))
    for k in range(N):
        Slice = Binogram[:,0,:,k]
        ThingyX[:,:,k] = skimage.transform.iradon_sart(Slice.T,theta=Angles).T
    ThingyY = np.zeros((N,N,N))
    for k in range(N):
        Slice = Binogram[:,1,:,k]
        ThingyY[:,:,k] = skimage.transform.iradon_sart(Slice.T,theta=Angles).T
    ThingyZ = np.zeros((N,N,N))
    for k in range(N):
        Slice = Binogram[:,2,:,k]
        ThingyZ[:,:,k] = skimage.transform.iradon_sart(Slice.T,theta=Angles).T
    Test_B = np.zeros((3,N,N,N))
    Test_B[:,:,:,:] = [ThingyX,ThingyY,ThingyZ]
    Test_B = Test_B.swapaxes(0,3)
    #Test_B = Test_B.swapaxes(1,2)
    Test_B = Test_B.swapaxes(0,1)
    return Test_B





# These functions are for iterative reconstruction of B from a polarimetric tomography experiment 
#First 3 loss functions, tbh never used laplacian so not sure if correct.
def thikonov_loss(x):
    diff_i = (x[1:, :, :, :] - x[:-1, :, :, :]).pow(2).sum()
    diff_j = (x[:, 1:, :, :] - x[:, :-1, :, :]).pow(2).sum()
    diff_k = (x[:, :, 1:, :] - x[:, :, :-1, :]).pow(2).sum()
    return diff_i + diff_j + diff_k

def total_variation_loss(x):
    diff_i = (x[1:, :, :, :] - x[:-1, :, :, :]).abs().sum()
    diff_j = (x[:, 1:, :, :] - x[:, :-1, :, :]).abs().sum()
    diff_k = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().sum()
    return diff_i + diff_j + diff_k

def laplacian_loss(x):
    laplacian_x = (
        x[2:, 1:-1, 1:-1, :] + x[:-2, 1:-1, 1:-1, :] +
        x[1:-1, 2:, 1:-1, :] + x[1:-1, :-2, 1:-1, :] +
        x[1:-1, 1:-1, 2:, :] + x[1:-1, 1:-1, :-2, :] -
        6 * x[1:-1, 1:-1, 1:-1, :]
    )
    return torch.sum(laplacian_x ** 2)
    
def loss_function_angular(full_predicted_measurements, full_true_measurements, voxel_grid, tik_lambda=0.5, tv_lambda=0.02, lap_lambda=0):
    """Calculates the loss of the reconstruction, and returns a loss for each angle"""
    Losses = []
    total_MSE_loss = 0
    tik_loss = tik_lambda * thikonov_loss(voxel_grid) #Thikonov
    tv_loss = tv_lambda * total_variation_loss(voxel_grid) #TV
    lap_loss = lap_lambda * laplacian_loss(voxel_grid) #Just make it 0, doesn't work...
    for i in range(len(full_predicted_measurements[:,0,0,0])):
        predicted_measurements = full_predicted_measurements[i,:,:,:]
        true_measurements = full_true_measurements[i,:,:,:]
        MSE_loss = torch.sum((predicted_measurements - true_measurements)**2)
        Losses.append(int(MSE_loss))
        total_MSE_loss += MSE_loss
    total_loss = total_MSE_loss + tik_loss + tv_loss + lap_loss
    Losses = torch.tensor(Losses + [tik_loss, tv_loss, lap_loss]) #Adds the regularization losses to the end of the loss list.
    return Losses, total_loss

def Optimize(Grid, Data, angles, lr=0.02,N=200, pixel_scale=1e-5, v=1000, w=[1],data_scale=1,Lp=[0.5, 0.02, 0],center=None):
    """Iterative optimizer for PNI experiments, uses ADAM to minimize loss between simulated PNI tomography experiment and real data. 

    
    Grid - Sample to be optimized. Probably sample magnetic field, dimensions N x N x N x 3 or something.
    Data - PNI tomography data, probably A,9,N,N dimensions, with A being angles.
    angles - Angles used to experiment, remember to check direction of rotation. Uses degrees not radians.
    pixel_scale - size of each voxel in Grid. [m]
    v - velocity of the neutron. If ToF use velocity list of neutrons, with list of corresponding weights as w.
    data_scale - Recon works best in the range of 1, so for mT etc we rescale so the Grid optimizer is not micro numbers. Not totally clear why this matters, but it seems to be important for converging nicely, so play around if stuff doesn't work.
    LP - Loss parameters for Thiknonov, Total variation and Laplacian(whatever that is).
    center - Potential center of rotation if off-center, do use with caution, not quite validated. 
    """
    
    voxel_grid = Grid.detach().clone().to(dtype=torch.float)
    voxel_grid.requires_grad_(True)
    start = tt.perf_counter()
    BMask = torch.ones_like(voxel_grid, dtype=torch.float)
    optimizer = torch.optim.Adam([voxel_grid], lr=lr) #Using ADAM
    
    lossmin = 1e6  # Track minimum loss
    Best_B = voxel_grid.clone()  # Initialize the best grid to return later (in case loss spikes)
    
    try:
        num_iterations = N
        for iteration in range(num_iterations):
            optimizer.zero_grad()
            
            # Forward pass
            predicted_measurements = forward_model(voxel_grid*data_scale, angles, v, pixel_scale, w,center=center)
            loss_list, loss = loss_function_angular(predicted_measurements, Data, voxel_grid, 
                                                    tik_lambda=Lp[0], tv_lambda=Lp[1], lap_lambda=Lp[2])
            
            # Check for NaNs
            if torch.isnan(loss):
                print(f"NaN loss encountered at iteration {iteration}")
                break
            
            # Update best loss and best guess
            if loss < lossmin:
                lossmin = loss
                Best_B = data_scale*voxel_grid.clone()
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Apply mask without gradient tracking
            with torch.no_grad():
                voxel_grid *= BMask
            
            # Print debug information every 10 iterations
            if iteration % 10 == 0:
                print(f"Iteration {iteration}, Loss: {loss}, Angular breakdown: {loss_list}, dt:{tt.perf_counter()-start}")
    
    except KeyboardInterrupt:
        # Handle manual interruption
        print(f"Optimization manually terminated at iteration {iteration}. Returning current voxel grid.")
        return Best_B
        
    # Return the current best voxel grid
    print(f"Finished optimizing.")
    with torch.no_grad():
        return data_scale*voxel_grid.detach()