"""
Configuration management for UAV-MemTune
"""

import os
import re
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv
from .exceptions import ConfigError


class Config:
    """Configuration manager for UAV system"""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration

        Args:
            config_path: Path to configuration file
        """
        # Load environment variables from .env file
        self._load_env_file()

        self.config_path = config_path or self._get_default_config_path()
        self.config = self._load_config()

    def _load_env_file(self):
        """Load environment variables from .env file"""
        # Try to load .env from the project root
        project_root = Path(__file__).parent.parent
        env_file = project_root / '.env'

        if env_file.exists():
            load_dotenv(env_file)
            print(f"Loaded environment variables from {env_file}")
        else:
            print("No .env file found, using system environment variables")

    def _get_default_config_path(self) -> str:
        """Get default configuration file path"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(current_dir, '..', 'config', 'default_config.yaml')

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            # Override with environment variables
            config = self._override_with_env(config)

            return config
        except FileNotFoundError:
            raise ConfigError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ConfigError(f"Invalid YAML configuration: {e}")

    def _override_with_env(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Override configuration with environment variables"""
        # API Keys
        if os.getenv('DASHSCOPE_API_KEY'):
            config.setdefault('api', {})['dashscope_key'] = os.getenv('DASHSCOPE_API_KEY')

        # Model versions
        if os.getenv('TEXT_MODEL_VERSION'):
            config.setdefault('models', {})['text'] = os.getenv('TEXT_MODEL_VERSION')

        if os.getenv('VISION_MODEL_VERSION'):
            config.setdefault('models', {})['vision'] = os.getenv('VISION_MODEL_VERSION')

        # Paths
        if os.getenv('DATA_DIR'):
            config.setdefault('paths', {})['data_dir'] = os.getenv('DATA_DIR')

        if os.getenv('OUTPUT_DIR'):
            config.setdefault('paths', {})['output_dir'] = os.getenv('OUTPUT_DIR')

        return config

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key (supports dot notation)"""
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any):
        """Set configuration value by key (supports dot notation)"""
        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def save(self, path: Optional[str] = None):
        """Save configuration to file"""
        save_path = path or self.config_path

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            raise ConfigError(f"Failed to save configuration: {e}")

    def get_api_key(self, provider: str) -> str:
        """Get API key for specified provider"""
        api_key = self.get(f'api.{provider}_key')
        if not api_key:
            raise ConfigError(f"API key not found for provider: {provider}")
        return api_key

    def get_model_version(self, model_type: str) -> str:
        """Get model version for specified type"""
        return self.get(f'models.{model_type}', 'qwen-max')
