"""
Validation tests to verify the testing infrastructure is properly set up.

These tests check that:
1. Basic pytest functionality works
2. Fixtures are properly loaded
3. PyTorch integration works
4. Coverage reporting is functional
5. Configuration loading works
"""

import pytest
import torch
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Any


class TestInfrastructure:
    """Test class to validate the testing infrastructure setup."""
    
    def test_basic_pytest_functionality(self):
        """Test that basic pytest functionality works."""
        assert True
        assert 1 + 1 == 2
        assert "hello" in "hello world"
    
    def test_fixtures_loading(self, temp_dir: Path, sample_config: Dict[str, Any]):
        """Test that custom fixtures are properly loaded."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test sample_config fixture
        assert isinstance(sample_config, dict)
        assert "model" in sample_config
        assert "training" in sample_config
        assert "data" in sample_config
    
    def test_pytorch_integration(self, device: torch.device, sample_tensor: torch.Tensor):
        """Test that PyTorch integration works properly."""
        # Test device fixture
        assert isinstance(device, torch.device)
        
        # Test tensor fixture
        assert isinstance(sample_tensor, torch.Tensor)
        assert sample_tensor.shape == (32, 128)
        
        # Test basic PyTorch operations
        result = torch.matmul(sample_tensor, sample_tensor.t())
        assert result.shape == (32, 32)
    
    def test_numpy_integration(self, sample_numpy_data: np.ndarray):
        """Test that NumPy integration works."""
        assert isinstance(sample_numpy_data, np.ndarray)
        assert sample_numpy_data.shape == (100, 128)
        assert sample_numpy_data.dtype == np.float32
        
        # Test basic numpy operations
        mean = np.mean(sample_numpy_data)
        assert isinstance(mean, (float, np.floating))
    
    def test_config_file_loading(self, config_file: Path, sample_config: Dict[str, Any]):
        """Test that YAML configuration loading works."""
        # Test that config file exists
        assert config_file.exists()
        assert config_file.suffix == ".yaml"
        
        # Test loading the config
        with open(config_file, 'r') as f:
            loaded_config = yaml.safe_load(f)
        
        assert loaded_config == sample_config
    
    def test_mock_objects(self, mock_model, mock_dataloader):
        """Test that mock objects are properly created."""
        # Test mock model
        assert mock_model is not None
        assert hasattr(mock_model, 'eval')
        assert hasattr(mock_model, 'train')
        assert hasattr(mock_model, 'forward')
        
        # Test mock dataloader
        assert mock_dataloader is not None
        assert hasattr(mock_dataloader, '__iter__')
        assert hasattr(mock_dataloader, '__len__')
        assert mock_dataloader.batch_size == 16
    
    def test_data_fixtures(self, sample_data_batch, sample_bearing_data, sample_fan_data):
        """Test domain-specific data fixtures."""
        # Test batch data
        features, labels = sample_data_batch
        assert features.shape == (32, 128)
        assert labels.shape == (32,)
        
        # Test bearing data
        assert "data" in sample_bearing_data
        assert "labels" in sample_bearing_data
        assert "domains" in sample_bearing_data
        assert len(sample_bearing_data["fault_types"]) == 4
        
        # Test fan data  
        assert "data" in sample_fan_data
        assert "labels" in sample_fan_data
        assert "domains" in sample_fan_data
        assert len(sample_fan_data["fault_types"]) == 5
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit test marker works."""
        assert True
    
    @pytest.mark.integration  
    def test_integration_marker(self):
        """Test that integration test marker works."""
        assert True
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow test marker works."""
        # Simulate a slow operation
        import time
        time.sleep(0.1)
        assert True
    
    def test_utility_functions(self, sample_tensor: torch.Tensor):
        """Test utility functions from conftest.py."""
        from tests.conftest import assert_tensor_equal
        
        # Test tensor equality assertion
        tensor_copy = sample_tensor.clone()
        assert_tensor_equal(sample_tensor, tensor_copy)
        
        # Test that assertion fails for different tensors
        different_tensor = torch.randn(32, 128)
        with pytest.raises(AssertionError):
            assert_tensor_equal(sample_tensor, different_tensor)


class TestCoverageReporting:
    """Test class to validate coverage reporting works."""
    
    def test_coverage_collection(self):
        """Test that coverage collection is working."""
        def sample_function(x: int) -> int:
            if x > 0:
                return x * 2
            else:
                return 0
        
        # Call the function to ensure it's covered
        result = sample_function(5)
        assert result == 10
        
        result = sample_function(-1)
        assert result == 0


# Test functions outside of classes
def test_standalone_function():
    """Test that standalone test functions work."""
    assert "pytest" in ["pytest", "unittest", "nose"]


def test_environment_setup():
    """Test that test environment is properly set up."""
    import os
    # This should be set by the setup_test_environment fixture
    assert os.environ.get("TESTING") == "1"


# Parametrized tests
@pytest.mark.parametrize("input_val,expected", [
    (1, 2),
    (2, 4), 
    (3, 6),
    (0, 0),
    (-1, -2)
])
def test_parametrized_multiplication(input_val: int, expected: int):
    """Test parametrized test functionality."""
    assert input_val * 2 == expected


@pytest.mark.parametrize("tensor_shape", [
    (10, 5),
    (32, 128),
    (1, 1024),
])
def test_parametrized_tensors(tensor_shape):
    """Test parametrized PyTorch tensor creation."""
    tensor = torch.randn(*tensor_shape)
    assert tensor.shape == tensor_shape
    assert tensor.dtype == torch.float32