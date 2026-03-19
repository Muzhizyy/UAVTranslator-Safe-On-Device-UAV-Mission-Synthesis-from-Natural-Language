"""
Custom exceptions for UAV-MemTune
"""


class UAVSystemError(Exception):
    """Base exception class for UAV system errors"""
    pass


class TaskError(UAVSystemError):
    """Exception raised when task processing fails"""
    pass


class MemoryError(UAVSystemError):
    """Exception raised when memory operations fail"""
    pass


class APIError(UAVSystemError):
    """Exception raised when API calls fail"""
    pass


class CoordinateError(UAVSystemError):
    """Exception raised when coordinate processing fails"""
    pass


class ConfigError(UAVSystemError):
    """Exception raised when configuration is invalid"""
    pass
