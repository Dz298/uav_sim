# uav_sim

![UAV Animation](data/quad_sim_animation.gif)

The library simulates and animates UAVs for analyzing controller's performance. This project uses Pixi for dependency management and environment setup.

## Quick Start

### Using Pixi (Recommended)

1. **Install Pixi** (if not already installed):
   ```bash
   curl -fsSL https://pixi.sh/install.sh | bash
   ```

2. **Set up the environment**:
   ```bash
   ./setup.sh
   ```

3. **Activate the environment and run simulation**:
   ```bash
   pixi shell
   pixi run simulate
   ```

### Alternative: Manual Setup

```bash
# Clone the repository
git clone https://github.com/Dz298/uav_sim.git

# Navigate to the project directory
cd uav_sim

# Install dependencies manually (not recommended)
pip install numpy matplotlib scipy pandas onnx onnxruntime pillow seaborn

# Run main code
python3 simulate.py

# Check data folder for results
```

## Available Commands

- `pixi run simulate` - Run the main UAV simulation

