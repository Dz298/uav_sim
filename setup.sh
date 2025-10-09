#!/bin/bash

# UAV Simulation Environment Setup Script
# This script sets up the Pixi environment for the UAV simulation project

set -e

echo "🚁 Setting up UAV Simulation Environment with Pixi..."

# Check if pixi is installed
if ! command -v pixi &> /dev/null; then
    echo "❌ Pixi is not installed. Installing Pixi..."
    curl -fsSL https://pixi.sh/install.sh | bash
    echo "✅ Pixi installed successfully!"
    echo "🔄 Please restart your shell or run 'source ~/.bashrc' to use pixi"
    exit 0
fi

echo "✅ Pixi is already installed"

# Install the environment
echo "📦 Installing project dependencies..."
pixi install

echo "🎯 Setting up environment features..."
echo "   - Default environment: Core dependencies + development tools"
echo "   - GPU environment: Includes GPU-accelerated ONNX Runtime"
echo "   - Minimal environment: Core dependencies only"

echo ""
echo "🎉 Setup complete! You can now use the following commands:"
echo ""
echo "   pixi shell                    # Activate the default environment"
echo "   pixi shell --feature gpu     # Activate with GPU support"
echo "   pixi shell --feature minimal # Activate minimal environment"
echo "   pixi run simulate            # Run the UAV simulation"
echo "   pixi run animate             # Run animation utilities"
echo ""
echo "📚 For more information, see .pixi/README.md"
