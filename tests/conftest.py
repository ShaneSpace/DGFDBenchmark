"""
Shared pytest fixtures for the DGFDBenchmark testing infrastructure.

This module provides common fixtures used across all test modules including:
- Temporary directories and files
- Mock configurations
- PyTorch tensors and data
- Device management
- Common test utilities
"""

import pytest
import tempfile
import shutil
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Generator, Tuple
import numpy as np
import torch
from unittest.mock import MagicMock


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory that gets cleaned up after the test."""
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def temp_file(temp_dir: Path) -> Path:
    """Create a temporary file in the temp directory."""
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.touch()
    return temp_file_path


@pytest.fixture
def sample_config() -> Dict[str, Any]:
    """Provide a sample configuration dictionary for testing."""
    return {
        "model": {
            "name": "test_model",
            "input_dim": 128,
            "hidden_dim": 64,
            "output_dim": 10,
            "dropout": 0.5
        },
        "training": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001,
            "weight_decay": 1e-4
        },
        "data": {
            "train_ratio": 0.8,
            "val_ratio": 0.1,
            "test_ratio": 0.1,
            "normalize": True
        }
    }


@pytest.fixture
def config_file(temp_dir: Path, sample_config: Dict[str, Any]) -> Path:
    """Create a temporary YAML config file."""
    config_path = temp_dir / "test_config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(sample_config, f)
    return config_path


@pytest.fixture
def device() -> torch.device:
    """Get the appropriate device for testing (CPU for CI, GPU if available)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_tensor() -> torch.Tensor:
    """Create a sample PyTorch tensor for testing."""
    return torch.randn(32, 128)  # batch_size=32, feature_dim=128


@pytest.fixture
def sample_labels() -> torch.Tensor:
    """Create sample labels for testing."""
    return torch.randint(0, 10, (32,))  # 32 samples, 10 classes


@pytest.fixture
def sample_data_batch(sample_tensor: torch.Tensor, sample_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create a sample data batch with features and labels."""
    return sample_tensor, sample_labels


@pytest.fixture
def mock_dataloader():
    """Create a mock PyTorch DataLoader."""
    mock_loader = MagicMock()
    mock_loader.__iter__.return_value = iter([
        (torch.randn(16, 128), torch.randint(0, 10, (16,))),
        (torch.randn(16, 128), torch.randint(0, 10, (16,))),
    ])
    mock_loader.__len__.return_value = 2
    mock_loader.batch_size = 16
    return mock_loader


@pytest.fixture
def sample_numpy_data() -> np.ndarray:
    """Create sample numpy array data for testing."""
    return np.random.randn(100, 128).astype(np.float32)


@pytest.fixture
def sample_numpy_labels() -> np.ndarray:
    """Create sample numpy array labels for testing."""
    return np.random.randint(0, 10, size=(100,)).astype(np.int64)


@pytest.fixture
def mock_model():
    """Create a mock PyTorch model for testing."""
    mock_model = MagicMock()
    mock_model.eval.return_value = mock_model
    mock_model.train.return_value = mock_model
    mock_model.forward.return_value = torch.randn(32, 10)
    mock_model.parameters.return_value = [torch.randn(10, 128, requires_grad=True)]
    return mock_model


@pytest.fixture
def mock_optimizer():
    """Create a mock optimizer for testing."""
    mock_opt = MagicMock()
    mock_opt.zero_grad = MagicMock()
    mock_opt.step = MagicMock()
    return mock_opt


@pytest.fixture
def sample_bearing_data() -> Dict[str, Any]:
    """Create sample bearing data structure for testing."""
    return {
        "data": np.random.randn(1000, 1024).astype(np.float32),
        "labels": np.random.randint(0, 4, 1000),
        "domains": np.random.randint(0, 3, 1000),
        "sample_rate": 12000,
        "fault_types": ["Normal", "InnerRace", "OuterRace", "Ball"]
    }


@pytest.fixture
def sample_fan_data() -> Dict[str, Any]:
    """Create sample fan data structure for testing."""
    return {
        "data": np.random.randn(800, 2048).astype(np.float32),
        "labels": np.random.randint(0, 5, 800),
        "domains": np.random.randint(0, 4, 800),
        "sample_rate": 25600,
        "fault_types": ["Normal", "Imbalance", "Misalignment", "BearingFault", "BladeFault"]
    }


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up the test environment (runs once per test session)."""
    # Set random seeds for reproducible tests
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Set environment variables for testing
    os.environ["TESTING"] = "1"
    
    yield
    
    # Cleanup after all tests
    if "TESTING" in os.environ:
        del os.environ["TESTING"]


@pytest.fixture
def capture_warnings():
    """Fixture to capture and filter warnings during testing."""
    import warnings
    with warnings.catch_warnings(record=True) as warning_list:
        warnings.simplefilter("always")
        yield warning_list


# Utility functions for tests
def assert_tensor_equal(tensor1: torch.Tensor, tensor2: torch.Tensor, rtol: float = 1e-5) -> None:
    """Assert that two tensors are equal within a tolerance."""
    assert torch.allclose(tensor1, tensor2, rtol=rtol), f"Tensors not equal: {tensor1} vs {tensor2}"


def assert_model_output_shape(model, input_tensor: torch.Tensor, expected_shape: Tuple[int, ...]) -> None:
    """Assert that model output has the expected shape."""
    with torch.no_grad():
        output = model(input_tensor)
        assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"