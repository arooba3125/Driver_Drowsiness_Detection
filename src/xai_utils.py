# Import OpenCV for resizing heatmaps and blending them onto BGR camera frames
import cv2
# Import NumPy for array dtype conversion and numeric operations on heatmap data
import numpy as np
# Import TensorFlow/Keras for building a partial model and computing Grad-CAM gradients
import tensorflow as tf

# Reuse Grad-CAM sub-models (building them every frame is very slow)
_GRADCAM_MODEL_CACHE = {}


# Scan the Keras model from output layers backward to find the last Conv2D layer used for Grad-CAM
def find_last_conv_layer_name(model):
    # Walk layers in reverse order because Grad-CAM typically uses the final convolutional feature map
    for layer in reversed(model.layers):
        # Conv2D layers produce spatial feature maps needed for pixel-level attribution heatmaps
        if isinstance(layer, tf.keras.layers.Conv2D):
            # Return the name so model.get_layer() can target it in make_gradcam_heatmap
            return layer.name
    # Fail fast if the model has no Conv2D layer (Grad-CAM cannot be computed)
    raise ValueError("No Conv2D layer found in model.")


def _get_gradcam_model(model, last_conv_layer_name):
    cache_key = (id(model), last_conv_layer_name)
    if cache_key not in _GRADCAM_MODEL_CACHE:
        _GRADCAM_MODEL_CACHE[cache_key] = tf.keras.models.Model(
            inputs=model.input,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output],
        )
    return _GRADCAM_MODEL_CACHE[cache_key]


# Compute a Grad-CAM heatmap highlighting image regions that most influenced the predicted class
def make_gradcam_heatmap(img_array, model, pred_index=None, last_conv_layer_name=None):
    # Auto-detect the last conv layer when the caller does not specify one explicitly
    if last_conv_layer_name is None:
        # Resolve layer name automatically when caller omits it
        last_conv_layer_name = find_last_conv_layer_name(model)

    grad_model = _get_gradcam_model(model, last_conv_layer_name)

    # GradientTape records operations so gradients of the target class score w.r.t. conv outputs can be taken
    with tf.GradientTape() as tape:
        # Forward pass through conv layer and classifier head in one call
        conv_outputs, predictions = grad_model(img_array, training=False)
        # Default to the argmax class if no specific class index was requested
        if pred_index is None:
            # Use highest-scoring class index when no target class specified
            pred_index = tf.argmax(predictions[0])
        # Scalar score for the chosen class — gradient of this drives the heatmap
        class_channel = predictions[:, pred_index]

    # Gradients of class score with respect to each spatial location in the conv feature map
    grads = tape.gradient(class_channel, conv_outputs)
    # Global-average-pool gradient weights across height/width for each conv channel (Grad-CAM weighting)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    # Drop batch dimension; conv_outputs[0] is shape (H, W, channels)
    conv_outputs = conv_outputs[0]

    # Weighted sum of conv channels produces a 2D spatial importance map
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    # Remove singleton dimension from the matrix multiply result
    heatmap = tf.squeeze(heatmap)

    # ReLU-normalize: keep only positive contributions and scale to [0, 1] for visualization
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    # Convert TensorFlow tensor to NumPy array for OpenCV overlay functions
    return heatmap.numpy()


# Blend a Grad-CAM heatmap onto the original BGR crop for human-readable XAI visualization
def overlay_gradcam_on_bgr_image(original_bgr, heatmap, alpha=0.4):
    # Scale normalized heatmap [0,1] to 8-bit grayscale values for colormap application
    heatmap_uint8 = np.uint8(255 * heatmap)
    # Map grayscale heat to JET colormap (blue=low importance, red=high importance)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    # Resize colored heatmap to match original crop width/height before blending
    heatmap_color = cv2.resize(
        heatmap_color,  # JET-colored heatmap at conv spatial resolution
        (original_bgr.shape[1], original_bgr.shape[0]),  # Target width/height of eye/mouth crop
        interpolation=cv2.INTER_LINEAR  # Smooth upsampling when heatmap is smaller than crop
    )
    # Weighted blend: (1-alpha)*original + alpha*heatmap — alpha controls heatmap visibility
    overlay = cv2.addWeighted(original_bgr, 1 - alpha, heatmap_color, alpha, 0)
    # Return the composite BGR image shown in XAI debug windows
    return overlay
