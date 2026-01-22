import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def grad_cam(model, image_tensor, target_class=None, conv_layer_name='conv2'):
#This Grad-CAM uses only PyTorch, NumPy and Matplotlib
#The image_tensor is: torch tensor of shape [1, 3, H, W]

    model.eval()
    gradients = []
    activations = []

    # Hooks
    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    # Register hooks
    conv_layer = getattr(model, conv_layer_name)
    conv_layer.register_forward_hook(forward_hook)
    conv_layer.register_backward_hook(backward_hook)

    # Forward pass
    output = model(image_tensor)
    if target_class is None:
        target_class = output.argmax(dim=1).item()

    # Backward pass
    model.zero_grad()
    class_score = output[0, target_class]
    class_score.backward()

    # Compute Grad-CAM
    gradient = gradients[0]
    activation = activations[0][0]
    weights = gradient.mean(dim=(1,2))
    cam = torch.zeros(activation.shape[1:], dtype=torch.float32)
    for i, w in enumerate(weights):
        cam += w * activation[i]
    cam = F.relu(cam)
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    # Resize heatmap to match input image size
    cam = cam.unsqueeze(0).unsqueeze(0)
    cam_resized = F.interpolate(cam, size=(image_tensor.shape[2], image_tensor.shape[3]), mode='bilinear', align_corners=False)
    cam_resized = cam_resized[0,0].detach().numpy()

    # Colormap
    heatmap_color = plt.cm.jet(cam_resized)[:,:,:3]

    # Original image normalized
    img_np = image_tensor[0].permute(1,2,0).numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
    superimposed = 0.6*img_np + 0.4*heatmap_color
    superimposed = np.clip(superimposed, 0,1)

    # Plot
    plt.figure(figsize=(6,6))
    plt.imshow(superimposed)
    plt.title(f"Grad-CAM: Class {target_class}")
    plt.axis('off')
    plt.show()