"""
API callers for various AI models
"""

import os
import json
import logging
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod

from core.exceptions import APIError


logger = logging.getLogger(__name__)


class BaseAPICaller(ABC):
    """Base class for API callers"""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self.metrics = {
            'total_calls': 0,
            'successful_calls': 0,
            'failed_calls': 0,
            'total_response_time': 0.0
        }

    @abstractmethod
    def call(self, prompt: str, **kwargs) -> str:
        """Make API call"""
        pass

    def _update_metrics(self, success: bool, response_time: float):
        """Update call metrics"""
        self.metrics['total_calls'] += 1
        self.metrics['total_response_time'] += response_time
        if success:
            self.metrics['successful_calls'] += 1
        else:
            self.metrics['failed_calls'] += 1

    @property
    def success_rate(self) -> float:
        """Get success rate"""
        if self.metrics['total_calls'] == 0:
            return 0.0
        return self.metrics['successful_calls'] / self.metrics['total_calls']

    @property
    def average_response_time(self) -> float:
        """Get average response time"""
        if self.metrics['total_calls'] == 0:
            return 0.0
        return self.metrics['total_response_time'] / self.metrics['total_calls']


class DashScopeTextAPI(BaseAPICaller):
    """DashScope text generation API"""

    def __init__(self, api_key: str, model: str = "qwen-max"):
        super().__init__(api_key, model)
        try:
            import dashscope
            self.client = dashscope
        except ImportError:
            raise APIError("dashscope package is required. Install with: pip install dashscope")

    def call(self, prompt: str, **kwargs) -> str:
        """Call DashScope text generation API"""
        import time

        start_time = time.time()
        success = False

        try:
            response = self.client.Generation.call(
                model=self.model,
                prompt=prompt,
                **kwargs
            )

            if response.status_code == 200:
                result = response.output.text
                success = True
                logger.debug(f"API call successful, response length: {len(result)}")
                return result
            else:
                error_msg = f"API call failed with status {response.status_code}: {response.message}"
                logger.error(error_msg)
                raise APIError(error_msg)

        except Exception as e:
            logger.error(f"API call error: {e}")
            raise APIError(f"Failed to call API: {e}")
        finally:
            response_time = time.time() - start_time
            self._update_metrics(success, response_time)


class DashScopeVisionAPI(BaseAPICaller):
    """DashScope vision API"""

    def __init__(self, api_key: str, model: str = "qwen-vl-max"):
        super().__init__(api_key, model)
        try:
            import dashscope
            self.client = dashscope
        except ImportError:
            raise APIError("dashscope package is required. Install with: pip install dashscope")

    def call(self, image_path: str, query: str, **kwargs) -> str:
        """Call DashScope vision API"""
        import time

        start_time = time.time()
        success = False

        try:
            # Validate image file
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")

            # Prepare messages
            messages = [
                {
                    'role': 'user',
                    'content': [
                        {'image': f"file://{image_path}"},
                        {'text': query}
                    ]
                }
            ]

            response = self.client.MultiModalConversation.call(
                model=self.model,
                messages=messages,
                **kwargs
            )

            if response.status_code == 200:
                content = response.output.choices[0].message.content

                # Debug logging for response format analysis
                logger.debug(f"Response content type: {type(content)}")
                logger.debug(f"Response content sample: {str(content)[:200]}...")

                # Enhanced response parsing for qwen-vl-max compatibility
                if isinstance(content, list) and len(content) > 0:
                    # Extract text from list of dictionaries (new format for qwen-vl-max)
                    logger.debug(f"List content with {len(content)} items")
                    if 'text' in content[0]:
                        result = content[0]['text']
                        logger.debug(f"Extracted text from content[0]['text']")
                    else:
                        result = str(content[0])
                        logger.debug(f"Converted content[0] to string")
                elif isinstance(content, str):
                    result = content
                    logger.debug(f"Content is already a string")
                else:
                    result = str(content)
                    logger.debug(f"Converted content to string as fallback")

                success = True
                logger.debug(f"Vision API call successful, response length: {len(result)}")
                return result
            else:
                error_msg = f"Vision API call failed with status {response.status_code}: {response.message}"
                logger.error(error_msg)
                raise APIError(error_msg)

        except Exception as e:
            logger.error(f"Vision API call error: {e}")
            raise APIError(f"Failed to call vision API: {e}")
        finally:
            response_time = time.time() - start_time
            self._update_metrics(success, response_time)


class DashScopeEmbeddingAPI(BaseAPICaller):
    """DashScope embedding API"""

    def __init__(self, api_key: str, model: str = "text-embedding-v1"):
        super().__init__(api_key, model)
        try:
            import dashscope
            self.client = dashscope
        except ImportError:
            raise APIError("dashscope package is required. Install with: pip install dashscope")

    def call(self, texts: List[str], **kwargs) -> List[List[float]]:
        import time

        start_time = time.time()
        success = False

        try:
            if isinstance(texts, str):
                text_list = [texts]
            elif isinstance(texts, list):
                text_list = texts
            else:
                raise APIError("Embedding input must be a string or list of strings")

            response = self.client.TextEmbedding.call(
                model=self.model,
                input=text_list,
                **kwargs,
            )

            if response.status_code != 200:
                error_msg = f"Embedding API failed with status {response.status_code}: {response.message}"
                logger.error(error_msg)
                raise APIError(error_msg)

            output = response.output
            embeddings_payload = None
            if isinstance(output, dict):
                embeddings_payload = output.get("embeddings") or output.get("data") or output.get("embedding")
            elif isinstance(output, list):
                embeddings_payload = output

            if embeddings_payload is None:
                raise APIError("Embedding API returned no embeddings")

            vectors: List[List[float]] = []
            for item in embeddings_payload:
                if isinstance(item, dict):
                    vector = item.get("embedding") or item.get("vector")
                else:
                    vector = item
                if isinstance(vector, list):
                    vectors.append(vector)

            success = True
            return vectors

        except Exception as error:
            logger.error(f"Embedding API call error: {error}")
            raise APIError(f"Failed to call embedding API: {error}")
        finally:
            response_time = time.time() - start_time
            self._update_metrics(success, response_time)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.call(texts)


class APICallerFactory:
    """Factory for creating API callers"""

    _instances = {}

    @classmethod
    def get_text_api(cls, api_key: str, model: str = "qwen-max") -> DashScopeTextAPI:
        """Get text API caller instance"""
        key = f"text_{model}"
        if key not in cls._instances:
            cls._instances[key] = DashScopeTextAPI(api_key, model)
        return cls._instances[key]

    @classmethod
    def get_vision_api(cls, api_key: str, model: str = "qwen-vl-max") -> DashScopeVisionAPI:
        """Get vision API caller instance"""
        key = f"vision_{model}"
        if key not in cls._instances:
            cls._instances[key] = DashScopeVisionAPI(api_key, model)
        return cls._instances[key]

    @classmethod
    def get_embedding_api(cls, api_key: str, model: str = "text-embedding-v1") -> DashScopeEmbeddingAPI:
        """Get embedding API caller instance"""
        key = f"embedding_{model}"
        if key not in cls._instances:
            cls._instances[key] = DashScopeEmbeddingAPI(api_key, model)
        return cls._instances[key]

    @classmethod
    def get_metrics(cls) -> Dict[str, Dict[str, Any]]:
        """Get metrics for all API callers"""
        metrics = {}
        for key, instance in cls._instances.items():
            metrics[key] = {
                'total_calls': instance.metrics['total_calls'],
                'success_rate': instance.success_rate,
                'average_response_time': instance.average_response_time
            }
        return metrics

    @classmethod
    def reset_metrics(cls):
        """Reset all metrics"""
        for instance in cls._instances.values():
            instance.metrics = {
                'total_calls': 0,
                'successful_calls': 0,
                'failed_calls': 0,
                'total_response_time': 0.0
            }


def setup_api_from_env() -> Dict[str, str]:
    """Setup API keys from environment variables"""
    api_keys = {}

    dashscope_key = os.getenv('DASHSCOPE_API_KEY')
    if dashscope_key:
        api_keys['dashscope'] = dashscope_key
        logger.info("DashScope API key found in environment")
    else:
        logger.warning("DASHSCOPE_API_KEY not found in environment variables")

    return api_keys
