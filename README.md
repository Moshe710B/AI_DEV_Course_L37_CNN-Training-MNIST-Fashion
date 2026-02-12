# Fashion-MNIST: Fully Connected vs CNN Architecture Comparison

A comprehensive study comparing **Fully Connected** and **CNN architectures** through image classification experiments on the Fashion-MNIST dataset. Includes hands-on Jupyter notebooks demonstrating why CNNs are superior for image data.

## Overview

This project trains and compares **one Fully Connected baseline** and **three CNN architectures** using **two loss functions** to help understand:
- **Why CNNs outperform Fully Connected networks for images** (FC baseline comparison)
- How network depth affects performance (Deep vs Baseline CNN)
- How network width affects performance (Wide vs Baseline CNN)
- Differences between sparse and categorical crossentropy losses
- Training dynamics, generalization, and model diagnostics
- The importance of choosing the right architecture for your data type

## Dataset

**Fashion-MNIST**: 70,000 grayscale images (28×28 pixels) of 10 fashion categories
- **Training**: 50,000 images
- **Validation**: 10,000 images
- **Test**: 10,000 images (untouched during training)

**Classes**: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

## Architectures

### 1. Baseline CNN
- **Structure**: 2 conv blocks (32→64 filters)
- **Purpose**: Simple reference architecture
- **Parameters**: 467,818
- **Performance**: **Best overall** (93.25% val, 92.80% test)

### 2. Deep CNN
- **Structure**: 4 conv blocks (32→64→128→256 filters)
- **Purpose**: Test if more layers improve learning
- **Parameters**: 4,385,770 (9.4× more than Baseline)
- **Performance**: Underperformed despite complexity (92.66% val, 92.04% test)

### 3. Wide CNN
- **Structure**: 2 conv blocks (64→128 filters)
- **Purpose**: Test if more filters per layer help
- **Parameters**: 1,867,466 (4× more than Baseline)
- **Performance**: Similar to Baseline (93.25% val, 92.14% test)

## Loss Functions

1. **Sparse Categorical Crossentropy**
   - Uses integer labels (0-9)
   - More memory efficient
   - No one-hot encoding needed

2. **Categorical Crossentropy**
   - Uses one-hot encoded labels
   - Traditional classification approach
   - Mathematically equivalent to sparse version

## Experiments

**Total Experiments**: 6 (3 architectures × 2 losses)

Each experiment includes:
- Training with early stopping (patience=5, max 20 epochs)
- Batch size: 64
- Optimizer: Adam (default learning rate)
- Metrics tracked: accuracy, loss
- Validation monitoring to prevent overfitting
- Best weights restored after early stopping

## What You'll Learn

1. **Model Architecture Design**
   - Impact of depth vs width
   - Parameter count vs performance
   - Training time trade-offs

2. **Training Dynamics**
   - Learning curves visualization
   - Early stopping behavior
   - Overfitting detection

3. **Evaluation & Diagnostics**
   - Confusion matrices
   - Per-class precision/recall/F1
   - Correct vs incorrect predictions
   - Generalization gap analysis

4. **Loss Function Comparison**
   - Performance differences
   - Practical considerations
   - When to use each

## Installation

### Google Colab (Recommended)
1. Upload both notebooks to Google Drive:
   - `fashion_mnist_fully_connected.ipynb` (baseline)
   - `fashion_mnist_cnn_comparison.ipynb` (main experiments)
2. Open with Google Colab
3. Run all cells (all dependencies pre-installed)

**Recommended Order**:
1. Start with `fashion_mnist_fully_connected.ipynb` to establish baseline (~10-15 min)
2. Then run `fashion_mnist_cnn_comparison.ipynb` to see CNN improvements (~5-6 hours)

### Local Jupyter
```bash
# Clone or download the repository
cd path/to/project

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter and run notebooks in order
jupyter notebook fashion_mnist_fully_connected.ipynb
jupyter notebook fashion_mnist_cnn_comparison.ipynb
```

## Requirements

- **Python**: 3.8+
- **TensorFlow**: 2.13+
- **NumPy**: 1.23+
- **Pandas**: 2.0+
- **Matplotlib**: 3.7+
- **Seaborn**: 0.12+
- **Scikit-learn**: 1.3+

See `requirements.txt` for complete list.

## Usage

1. Open the notebook
2. Run cells sequentially from top to bottom
3. **Total runtime**: ~5-6 hours on CPU (experiments completed in ~21,000 seconds total)
   - With GPU: Expected 30-60 minutes
   - Individual models: 20-100 minutes each depending on architecture
4. All outputs, plots, and metrics are generated automatically

### Key Sections

1. **Setup**: Import libraries, set seeds
2. **Data Loading**: Load and inspect Fashion-MNIST
3. **Preprocessing**: Normalize and split data
4. **Utilities**: Define helper functions
5. **Model Definitions**: Create three architectures
6. **Experiment Runner**: Training pipeline
7. **Run Experiments**: Train all 6 configurations
8. **Results Comparison**: Analyze and compare
9. **Test Evaluation**: Final evaluation on test set
10. **Conclusions**: Summary and recommendations

## Output Examples

### Training Metrics
- Validation accuracy comparison across models
- Training time comparison
- Parameter counts
- Learning curves (accuracy/loss)

### Visualizations Generated
- **Sample Images**: One image from each of the 10 Fashion-MNIST classes
- **Class Distribution**: Bar chart showing balanced dataset (6000 per class)
- **Learning Curves**: Training/validation accuracy and loss plots for each of the 6 experiments
- **Accuracy Comparison**: Bar chart comparing best validation accuracy across all models
- **Training Time Comparison**: Bar chart showing computational cost of each configuration
- **Architecture Comparison**: Line plots comparing validation accuracy/loss across architectures
- **Confusion Matrix**: Heatmap showing classification performance per class for best model
- **Prediction Samples**:
  - 15 correctly classified images with confidence scores
  - 15 incorrectly classified images with true/predicted labels

### Evaluation Metrics
- Confusion matrices (10×10 for all fashion categories)
- Classification reports (precision/recall/F1 per class)
- Generalization gap analysis (validation vs test performance)
- Per-class accuracy breakdown

#### Correct Predictions Examples
The model successfully classified these Fashion-MNIST items with high confidence:

![Correct Predictions with Confidence Scores](Correct_Predictions.jpg)

#### Incorrect Predictions Analysis
Understanding where the model fails helps identify areas for improvement:

![Incorrect Predictions - True vs Predicted Labels](Incorrect_Predictions.jpg)

### Comprehensive Results Comparison

| Architecture | Loss Function | Parameters | Epochs Trained | Best Val Acc | Final Val Acc | Training Time (s) |
|-------------|---------------|------------|----------------|--------------|---------------|-------------------|
| Baseline    | Sparse        | 467,818    | 20             | 0.9325       | 0.9316        | 1850.4           |
| Baseline    | Categorical   | 467,818    | 12             | 0.9294       | 0.9261        | 1168.1           |
| Deep        | Sparse        | 4,385,770  | 16             | 0.9266       | 0.9266        | 4906.6           |
| Deep        | Categorical   | 4,385,770  | 20             | 0.9259       | 0.9247        | 5954.8           |
| Wide        | Sparse        | 1,867,466  | 11             | 0.9325       | 0.9325        | 3071.8           |
| Wide        | Categorical   | 1,867,466  | 12             | 0.9297       | 0.9295        | 3402.8           |

![Best Validation Accuracy and Training Times Comparison](Best_Validation%20and%20Training_Times.jpg)

### Test Set Evaluation (Final Performance)

| Architecture | Loss        | Val Acc | Test Acc | Generalization Gap |
|-------------|-------------|---------|----------|--------------------|
| Baseline    | Sparse      | 0.9325  | 0.9280   | 0.0045            |
| Baseline    | Categorical | 0.9294  | 0.9201   | 0.0093            |
| Deep        | Sparse      | 0.9266  | 0.9204   | 0.0062            |
| Deep        | Categorical | 0.9259  | 0.9199   | 0.0060            |
| Wide        | Sparse      | 0.9325  | 0.9214   | 0.0111            |
| Wide        | Categorical | 0.9297  | 0.9240   | 0.0057            |

### Learning Curves - Best Model (Baseline with Sparse Loss)

![Baseline-Sparse Training History](Baseline-Spars_Epochs.jpg)

The learning curves above show the training dynamics of the best-performing model across 20 epochs, demonstrating excellent convergence and minimal overfitting.

![Baseline-Sparse Additional Analysis](Baseline-Spars_Graphs.jpg)

### Learning Curves - Wide Model (Categorical Loss)

![Wide-Categorical Training Analysis](Wide-Categorical_Graphs.jpg)

## Key Findings (Actual Results)

### 1. Best Model
- **Architecture**: Baseline CNN
- **Loss Function**: Sparse Categorical Crossentropy
- **Validation Accuracy**: 0.9325
- **Test Accuracy**: 0.9280
- **Parameters**: 467,818
- **Training Time**: 1850.4 seconds

### 2. Loss Function Comparison
- **Sparse Categorical Crossentropy**: 0.9305 (average across all architectures)
- **Categorical Crossentropy**: 0.9283 (average across all architectures)
- **Conclusion**: Both losses perform similarly. Use Sparse for efficiency (no one-hot encoding required).

### 3. Architecture Comparison
- **Baseline CNN**: 0.9310 (avg), 467,818 params - **Best parameter efficiency**
- **Deep CNN**: 0.9262 (avg), 4,385,770 params - More params didn't improve performance
- **Wide CNN**: 0.9311 (avg), 1,867,466 params - Similar to Baseline with 4× parameters

### 4. Generalization Performance
All models showed excellent generalization with small validation-test gaps:
- Baseline (Sparse): 0.0045 gap - **Excellent**
- Wide (Categorical): 0.0057 gap - **Good**
- Deep (Sparse): 0.0062 gap - **Good**
- Deep (Categorical): 0.0060 gap - **Good**
- Baseline (Categorical): 0.0093 gap - **Good**
- Wide (Sparse): 0.0111 gap - **Fair**

### 5. Training Efficiency
- **Fastest**: Baseline (Categorical) - 1168.1 seconds
- **Slowest**: Deep (Categorical) - 5954.8 seconds
- **Insight**: Deep CNN took 5× longer than Baseline but achieved lower accuracy

### 6. Key Insights
1. **More parameters ≠ better performance**: Baseline outperformed Deep CNN with 10× fewer parameters
2. **Depth vs Width**: Neither helped significantly for this dataset - simple architecture was optimal
3. **Loss functions**: Negligible difference in performance; prefer Sparse for memory efficiency
4. **Sweet spot**: Baseline architecture (467K params) provides best accuracy/efficiency trade-off

## Fully Connected Baseline Comparison

Before diving into CNNs, we establish a **Fully Connected (Dense/MLP)** baseline to understand why CNNs are superior for image classification.

### What is a Fully Connected Network?

A **Fully Connected (FC)** network, also known as a **Dense** or **Multi-Layer Perceptron (MLP)**, is the simplest type of neural network where:
- Every neuron in one layer connects to **every** neuron in the next layer
- No convolutional layers - just stacked dense layers
- Input images must be **flattened** (28×28 → 784 values)
- **Spatial information is lost** during flattening

### Why Compare FC vs CNN?

1. **Establish a Baseline**: Understand what accuracy is achievable without specialized architectures
2. **Appreciate CNNs**: See the 3-5% improvement CNNs provide
3. **Educational Value**: Learn why architecture choice matters
4. **Scientific Method**: Always compare against simpler baselines

### Fully Connected Architecture

**Structure**: Input(784) → Dense(256) → Dropout(0.3) → Dense(128) → Dropout(0.3) → Output(10)

![Fully Connected Model Architecture](Fully_Connected_Model_Table.jpg)

**Key Characteristics**:
- **Parameters**: ~235,000
- **Input**: Flattened 784-element vector (loses 2D spatial structure)
- **Hidden Layers**: 2 dense layers with ReLU activation
- **Regularization**: Dropout (30%) to prevent overfitting
- **Output**: 10 neurons with softmax for classification

### Training Performance

![Fully Connected Learning Curves](Fully_Connected_Epochs.jpg)

The learning curves show:
- **Convergence**: Model reaches peak performance quickly (around epoch 8-10)
- **Overfitting**: Slight gap between training and validation curves
- **Plateau**: Limited capacity to learn complex spatial patterns

### Detailed Analysis

![Fully Connected Detailed Graphs](Fully_Connected_Graph.jpg)

### Results Summary

| Metric | Fully Connected | Baseline CNN | Improvement |
|--------|----------------|--------------|-------------|
| **Test Accuracy** | ~87-89% | 92.80% | **+3-5%** |
| **Parameters** | 235,000 | 467,818 | 2× more |
| **Training Time** | Faster (~600-800s) | Slower (~1850s) | 2.5× longer |
| **Spatial Awareness** | ❌ Lost (flattened) | ✅ Preserved | Critical |
| **Best For** | Tabular data | Images | Domain-specific |

### Why CNNs Outperform Fully Connected Networks

#### 1. **Spatial Structure Preservation**
- **FC**: Flattening destroys spatial relationships between pixels
  - Pixel at position (5,10) and (5,11) treated as unrelated features
- **CNN**: Preserves 2D structure throughout the network
  - Convolution filters detect local patterns (edges, textures)

#### 2. **Parameter Efficiency**
- **FC**: Every connection has unique weight → massive parameters
  - Example: 784 inputs × 256 neurons = 200,704 parameters (just first layer!)
- **CNN**: Weight sharing → same filter scans entire image
  - Example: 32 filters (3×3) = only 288 parameters per conv layer

#### 3. **Translation Invariance**
- **FC**: Pattern at different positions requires different weights
  - "Sneaker sole" at top vs bottom = different features to learn
- **CNN**: Same filter detects pattern anywhere in image
  - Learns "sneaker sole" once, detects it everywhere

#### 4. **Hierarchical Feature Learning**
- **FC**: All features learned at once, no hierarchy
  - Dense layers mix global and local information indiscriminately
- **CNN**: Progressive abstraction (edges → textures → parts → objects)
  - Early conv layers: Simple edges and curves
  - Middle conv layers: Textures and patterns
  - Later conv layers: Object parts and shapes

### Visual Comparison: How Each Processes an Image

**Fully Connected**:
```
Input: [28, 28]
   ↓ FLATTEN (loses spatial info)
   ↓ [784]
   ↓ Dense(256) - all 784 features connected to all 256 neurons
   ↓ Dense(128) - global feature mixing
   ↓ Output(10) - classification
```

**CNN (Baseline)**:
```
Input: [28, 28, 1]
   ↓ Conv2D(32) - detect 32 local patterns (edges, curves)
   ↓ [28, 28, 32] spatial structure preserved
   ↓ MaxPool - reduce to [14, 14, 32]
   ↓ Conv2D(64) - combine patterns into textures
   ↓ [14, 14, 64] still spatial!
   ↓ MaxPool - reduce to [7, 7, 64]
   ↓ Flatten - [3,136]
   ↓ Dense(128) - high-level reasoning
   ↓ Output(10) - classification
```

### Common Misclassifications: FC vs CNN

**Fully Connected struggles with**:
- **Shirt vs T-shirt/top**: Similar global pixel distribution
- **Pullover vs Coat**: Spatial details critical for distinction
- **Sneaker vs Ankle boot**: Requires understanding of shoe structure

**CNNs handle better because**:
- Convolutional filters detect specific patterns (collar, sleeves, soles)
- Spatial pooling maintains location information
- Hierarchical learning builds complex feature representations

### When to Use Each Architecture

| Use Case | Recommended Architecture |
|----------|-------------------------|
| **Images, spatial data** | ✅ CNN (preserves structure) |
| **Tabular data, feature vectors** | ✅ Fully Connected (no spatial structure) |
| **Time series (sequential)** | ✅ RNN/LSTM/Transformer |
| **Text (language)** | ✅ Transformer/LSTM |
| **Small datasets (<1K samples)** | ⚠️ FC with regularization |
| **Large images (>128×128)** | ✅ Deep CNN (ResNet, EfficientNet) |

### Key Takeaways

1. ✅ **Fully Connected achieves ~87-89%** - respectable for simple architecture
2. ✅ **CNNs achieve ~92-93%** - 3-5% improvement from spatial awareness
3. ✅ **Architecture matters** - choosing the right model for your data type is crucial
4. ✅ **CNNs are specialized** - designed specifically for grid-like data (images)
5. ✅ **Always baseline** - compare complex models against simpler alternatives

### Running the Fully Connected Notebook

The `fashion_mnist_fully_connected.ipynb` notebook provides:
- Complete implementation of FC baseline
- Side-by-side comparison with CNN results
- Visualization of what FC networks learn
- Hands-on understanding of architecture trade-offs

**Expected Runtime**: 10-15 minutes on CPU, 3-5 minutes on GPU

---

## Next Steps for Learning

After running this notebook, try:
- Adding batch normalization
- Implementing learning rate scheduling
- Using data augmentation
- Trying residual connections
- Experimenting with different optimizers
- Building ensemble models

## Reproducibility

- Random seeds set for NumPy and TensorFlow
- Deterministic data splits
- Fixed training hyperparameters
- Consistent across runs

## Project Structure

```
L37 - DL and Image processing/
├── fashion_mnist_cnn_comparison.ipynb      # Main CNN experiments (6 models)
├── fashion_mnist_fully_connected.ipynb     # Fully Connected baseline
├── requirements.txt                         # Dependencies
├── README.md                               # This file
│
├── CNN Results (JPGs):
│   ├── Best_Validation and Training_Times.jpg
│   ├── Baseline-Spars_Epochs.jpg
│   ├── Baseline-Spars_Graphs.jpg
│   ├── Wide-Categorical_Graphs.jpg
│   ├── Correct_Predictions.jpg
│   └── Incorrect_Predictions.jpg
│
└── Fully Connected Results (JPGs):
    ├── Fully_Connected_Model_Table.jpg
    ├── Fully_Connected_Epochs.jpg
    └── Fully_Connected_Graph.jpg
```

## Troubleshooting

### Out of Memory
- Reduce batch size to 16
- Use fewer filters in Wide CNN
- Close other applications

### Slow Training
- Use Google Colab with GPU runtime (Runtime → Change runtime type → GPU)
- Reduce number of epochs
- Use smaller model (Baseline)

### Import Errors
```bash
pip install --upgrade tensorflow numpy pandas matplotlib seaborn scikit-learn
```

## Educational Context

This notebook is designed for:
- Deep learning students
- AI/ML course assignments
- Self-study and experimentation
- Understanding CNN architectures
- Practical TensorFlow/Keras experience

## License

This project is for educational purposes. Feel free to modify and extend for learning.

## Author

Created as a teaching tool for AI/ML deep learning course.

## Acknowledgments

- Fashion-MNIST dataset by Zalando Research
- TensorFlow/Keras teams
- Scikit-learn contributors

---

**Happy Learning! 🚀**

For questions or improvements, please refer to the notebook's inline comments and markdown explanations.
